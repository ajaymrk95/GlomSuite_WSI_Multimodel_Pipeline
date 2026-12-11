"""
app.py — Streamlit UI Shell
============================
Thin presentation layer.  All computation lives in  core/ .

Doctors enter a WSI path → pipeline runs automatically:
  Stage 1 : SegFormer segmentation → stitched binary mask + interactive QuPath viewer
  Stage 2 : Connected-components glomeruli extraction
  Stage 3 : CellViT / StarDist nuclei segmentation & cellularity profiling
  Stage 4 : Per-glomerulus 3-panel visualisations (side-by-side comparison)
  Stage 5 : Aggregate metrics, distributions, CSV / PDF downloads
"""
from __future__ import annotations

import base64
import gc
import io
import json
import os
import re
import sys
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# ---------------------------------------------------------------------------
#  Ensure  core/  is importable regardless of CWD
# ---------------------------------------------------------------------------
TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOL_DIR not in sys.path:
    sys.path.insert(0, TOOL_DIR)

from core.config import (
    CELLVIT_ZOOM_FACTOR,
    DEFAULT_CELLVIT_WEIGHTS,
    DEFAULT_SEGFORMER_WEIGHTS,
    DEFAULT_STARDIST_BASEDIR,
    DEFAULT_STARDIST_MODEL_NAME,
    DEFAULT_ZOOM_FACTOR,
    OVERLAY_CONTOUR_RGB,
    OVERLAY_DEFAULT_ALPHA,
    OVERLAY_FILL_RGB,
    SEGFORMER_MIN_AREA_PX,
    THEME,
)
from core.data_models import GlomerulusData
from core.file_io import count_wsi_specimens_and_cores, extract_micron_per_pixel
from core.segmentation import run_segformer_inference
from core.glomeruli_extraction import extract_glomeruli_from_crops
from core.cellvit_detection import run_cellvit_profiling
from core.nuclei_detection import run_stardist_profiling
from core.visualization import (
    make_3panel_figure,
    make_3panel_figure_bytes,
    make_mask_overlay,
)
from mask_to_geojson import export_glomeruli_to_geojson
from classify_wsi_individual_patient_meta import (
    BENCHMARKS_JSON,
    MIN_GLOM_AREA_PX,
    RESULTS_DIR as DEFAULT_FINAL_REPORT_DIR,
    classify_glom,
    count_specimens_from_wsi_path,
    make_mahalanobis_scatter_figure,
    make_probability_density_figure,
    build_text_report_string,
    parse_patient_metadata,
    save_all_classification_outputs,
)


# ===================================================================
#  Helpers: Data Normalization & QuPath Interactive Canvas Builder
# ===================================================================

def _normalize_glomeruli_state(glomeruli: List[GlomerulusData], mpp: float) -> None:
    """
    Ensure every GlomerulusData instance in session_state has valid numeric
    `pixel_count`, `area_um2`, and `model_results` attributes synced to `mpp`.
    """
    for g in glomeruli:
        px = getattr(g, "pixel_count", None)
        if px is None or int(px) <= 0:
            cm = getattr(g, "crop_mask", None)
            px = int(np.sum(cm > 0)) if cm is not None else 0
        g.pixel_count = int(px)

        g.area_um2 = float(g.pixel_count) * (float(mpp) ** 2)
        if g.area_um2 > 0 and getattr(g, "nuclei_count", 0) > 0:
            g.cellularity_density = (float(g.nuclei_count) / g.area_um2) * 1000.0

        if not hasattr(g, "model_results") or g.model_results is None:
            g.model_results = {}
        else:
            for m_info in g.model_results.values():
                if isinstance(m_info, dict) and "nuclei_count" in m_info and g.area_um2 > 0:
                    m_info["cellularity_density"] = (float(m_info["nuclei_count"]) / g.area_um2) * 1000.0


def _rgb_to_DataURL(rgb: np.ndarray, fmt: str = ".jpg", quality: int = 88) -> str:
    """Encode an RGB uint8 numpy image as a base64 Data URL."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if fmt == ".jpg":
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        mime = "image/jpeg"
    else:
        ok, buf = cv2.imencode(".png", bgr)
        mime = "image/png"
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def load_wsi_pyramid_and_tissue_tiles(
    wsi_path: str,
    overview_px: int = 2048,
    highres_target_px: int = 16000,
    tile_px: int = 1024,
) -> tuple[np.ndarray, tuple[int, int], list[dict]]:
    """
    Fast multi-resolution pyramid loader for QuPath-level whole-slide zoom quality:
      1. Reads the WSI level-0 dimensions from header without loading gigapixels into RAM.
      2. Selects the high-resolution TIFF pyramid frame (~15,872 x 15,872 px) directly.
      3. Generates the overview thumbnail AND slices all non-glass tissue regions
         into crisp 1024x1024 high-resolution tiles mapped to exact WSI coordinates.
    """
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None

    hr_arr = None
    wsi_w, wsi_h = 0, 0

    # 1. Fast path: read built-in TIFF pyramid frame via PIL without loading Level-0
    try:
        im = Image.open(wsi_path)
        wsi_w, wsi_h = im.size
        n_frames = getattr(im, "n_frames", 1)
        best_frame = 0
        for i in range(n_frames):
            im.seek(i)
            fw, fh = im.size
            if max(fw, fh) <= highres_target_px:
                best_frame = i
                break
        im.seek(best_frame)
        hr_arr = np.array(im.convert("RGB"))
        # If single-frame huge TIFF, downsample to highres_target_px
        if max(hr_arr.shape[:2]) > highres_target_px:
            sc = float(highres_target_px) / float(max(hr_arr.shape[:2]))
            hr_arr = cv2.resize(
                hr_arr,
                (max(1, int(hr_arr.shape[1] * sc)), max(1, int(hr_arr.shape[0] * sc))),
                interpolation=cv2.INTER_AREA,
            )
    except Exception:
        hr_arr = None

    # 2. Fallback: open_wsi (OpenSlide pyramid level or cv2 array)
    if hr_arr is None:
        from core.file_io import open_wsi, get_wsi_dimensions
        wsi_obj, mode = open_wsi(wsi_path)
        wsi_w, wsi_h = get_wsi_dimensions(wsi_obj, mode)
        if mode == "openslide":
            best_lvl = 0
            for lvl, (lw, lh) in enumerate(wsi_obj.level_dimensions):
                if max(lw, lh) <= highres_target_px:
                    best_lvl = lvl
                    break
            lw, lh = wsi_obj.level_dimensions[best_lvl]
            hr_arr = np.array(wsi_obj.read_region((0, 0), best_lvl, (lw, lh)).convert("RGB"))
        else:
            step = max(1, max(wsi_h, wsi_w) // highres_target_px)
            hr_arr = np.ascontiguousarray(wsi_obj[::step, ::step]).copy()
            del wsi_obj
            gc.collect()

    fh, fw = hr_arr.shape[:2]

    # 3. Build overview thumbnail from hr_arr
    if max(fh, fw) > overview_px:
        sc_ov = float(overview_px) / float(max(fh, fw))
        thumb = cv2.resize(
            hr_arr,
            (max(1, int(round(fw * sc_ov))), max(1, int(round(fh * sc_ov)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        thumb = hr_arr.copy()

    # 4. Extract high-resolution non-glass tissue tiles across the entire slide
    tissue_tiles: list[dict] = []
    for y in range(0, fh, tile_px):
        th = min(tile_px, fh - y)
        for x in range(0, fw, tile_px):
            tw = min(tile_px, fw - x)
            patch = hr_arr[y : y + th, x : x + tw]
            if patch.size == 0:
                continue

            # Fast subsampled glass screening (skips blank white glass background)
            sub = patch[::8, ::8] if (th >= 16 and tw >= 16) else patch
            if float(np.mean(sub)) > 243.0 and float(np.std(sub)) < 4.5:
                continue
            min_ch = np.min(sub, axis=2)
            sat_ch = np.max(sub, axis=2).astype(np.int16) - min_ch.astype(np.int16)
            if float(np.mean((min_ch < 234) | (sat_ch > 11))) < 0.006:
                continue

            url = _rgb_to_DataURL(patch, fmt=".jpg", quality=88)
            if url:
                wsi_x0 = int(round(x * wsi_w / float(fw)))
                wsi_y0 = int(round(y * wsi_h / float(fh)))
                wsi_x1 = int(round((x + tw) * wsi_w / float(fw)))
                wsi_y1 = int(round((y + th) * wsi_h / float(fh)))
                tissue_tiles.append({
                    "x": wsi_x0,
                    "y": wsi_y0,
                    "w": max(1, wsi_x1 - wsi_x0),
                    "h": max(1, wsi_y1 - wsi_y0),
                    "url": url,
                })

    return thumb, (wsi_w, wsi_h), tissue_tiles


def build_qupath_viewer_html(
    thumb_rgb: np.ndarray,
    wsi_w: int,
    wsi_h: int,
    mpp: float,
    tissue_tiles: Optional[List[dict]] = None,
    seg_mask: Optional[np.ndarray] = None,
    glomeruli: Optional[List[GlomerulusData]] = None,
    default_alpha: float = 0.40,
) -> str:
    """
    Build a self-contained, 60 FPS QuPath-style interactive HTML5 Canvas viewer:
      - Smooth mouse drag-to-pan and scroll-wheel zoom anchored at cursor
      - Top-right QuPath Mini-Map overview with clickable/draggable viewport box
      - Multi-resolution rendering: embeds full-resolution H&E glomerulus crops
        (`g.crop_rgb`), exact segmentation polygon contours, and detected nuclei
        centroids (`StarDist` & `CellViT`) at their exact slide coordinates!
      - Clickable Glomerulus Quick-Jump pills (`G001`, `G002`, ...) and live
        cursor coordinates + physical scale bar (`µm`).
    """
    th_h, th_w = thumb_rgb.shape[:2]
    slide_data_url = _rgb_to_DataURL(thumb_rgb, fmt=".jpg", quality=90)

    # Build transparent RGBA mask overlay at thumbnail resolution if seg_mask exists
    mask_data_url = ""
    if seg_mask is not None:
        step = max(1, min(seg_mask.shape[0] // (2 * th_h), seg_mask.shape[1] // (2 * th_w)))
        mask_sub = np.ascontiguousarray(seg_mask[::step, ::step])
        mask_small = cv2.resize(mask_sub, (th_w, th_h), interpolation=cv2.INTER_AREA)
        inside = mask_small > 127
        rgba = np.zeros((th_h, th_w, 4), dtype=np.uint8)
        rgba[inside, 0] = OVERLAY_FILL_RGB[2]  # B
        rgba[inside, 1] = OVERLAY_FILL_RGB[1]  # G
        rgba[inside, 2] = OVERLAY_FILL_RGB[0]  # R
        rgba[inside, 3] = 255
        ok, buf = cv2.imencode(".png", rgba)
        if ok:
            mask_data_url = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    # Package high-res glomerulus crops, contours, and nuclei coordinates
    glom_payload = []
    if glomeruli:
        for g in glomeruli:
            # Extract simplified contour points in local crop coordinates
            contours_local = []
            if g.crop_mask is not None and np.any(g.crop_mask > 0):
                cnts, _ = cv2.findContours(
                    (g.crop_mask > 0).astype(np.uint8),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                for c in cnts:
                    if len(c) >= 3:
                        epsilon = 1.5
                        approx = cv2.approxPolyDP(c, epsilon, True)
                        pts = [[int(pt[0][0]), int(pt[0][1])] for pt in approx]
                        if len(pts) >= 3:
                            contours_local.append(pts)

            m_res = getattr(g, "model_results", {}) or {}
            sd_info = m_res.get("StarDist", {})
            cv_info = m_res.get("CellViT", {})

            sd_pts = list(zip(sd_info.get("valid_nuc_x", []), sd_info.get("valid_nuc_y", [])))
            cv_pts = list(zip(cv_info.get("valid_nuc_x", []), cv_info.get("valid_nuc_y", [])))
            active_pts = list(zip(getattr(g, "valid_nuc_x", []), getattr(g, "valid_nuc_y", [])))

            # Encode full-res crop so zooming into a glomerulus shows sharp full-res histology
            crop_url = _rgb_to_DataURL(g.crop_rgb, fmt=".jpg", quality=92) if g.crop_rgb is not None else ""

            glom_payload.append({
                "gid": int(g.gid),
                "label": f"G{int(g.gid):03d}",
                "x": int(g.x),
                "y": int(g.y),
                "w": int(g.w),
                "h": int(g.h),
                "area_um2": round(float(getattr(g, "area_um2", 0.0)), 1),
                "nuclei_count": int(getattr(g, "nuclei_count", 0)),
                "density": round(float(getattr(g, "cellularity_density", 0.0)), 2),
                "sd_count": sd_info.get("nuclei_count", None),
                "cv_count": cv_info.get("nuclei_count", None),
                "crop_url": crop_url,
                "contours": contours_local,
                "active_pts": active_pts,
                "sd_pts": sd_pts,
                "cv_pts": cv_pts,
            })

    gloms_json = json.dumps(glom_payload)
    tissue_tiles_json = json.dumps(tissue_tiles or [])

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
      * {{ box-sizing: border-box; user-select: none; -webkit-user-select: none; }}
      body {{
        margin: 0; padding: 0;
        background: #121212; color: #ededed;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        overflow: hidden;
      }}
      .qp-wrapper {{
        display: flex; flex-direction: column;
        width: 100%; height: 670px;
        background: #161616;
        border: 1px solid #2e2e2e;
        border-radius: 8px;
        overflow: hidden;
      }}
      .qp-toolbar {{
        display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
        padding: 8px 12px;
        background: #1c1c1c;
        border-bottom: 1px solid #2e2e2e;
        font-size: 12px;
      }}
      .qp-btn {{
        background: #262626; color: #ededed;
        border: 1px solid #3a3a3a; border-radius: 5px;
        padding: 4px 9px; font-size: 12px; font-weight: 600;
        cursor: pointer; transition: all 0.12s;
      }}
      .qp-btn:hover {{ background: #3ecf8e; color: #000; border-color: #3ecf8e; }}
      .qp-btn.active {{ background: #3ecf8e; color: #000; border-color: #3ecf8e; }}
      .qp-sep {{ width: 1px; height: 20px; background: #333; margin: 0 2px; }}
      .qp-ctrl {{ display: flex; align-items: center; gap: 5px; color: #ccc; }}
      .qp-ctrl input[type="range"] {{ width: 75px; accent-color: #3ecf8e; cursor: pointer; }}
      .qp-ctrl select {{
        background: #262626; color: #ededed; border: 1px solid #3a3a3a;
        border-radius: 4px; padding: 3px 6px; font-size: 12px;
      }}
      .qp-glom-bar {{
        display: flex; align-items: center; gap: 6px;
        padding: 6px 12px;
        background: #181818;
        border-bottom: 1px solid #262626;
        overflow-x: auto; white-space: nowrap;
        font-size: 11.5px;
      }}
      .qp-pill {{
        display: inline-block;
        background: #232323; color: #ddd;
        border: 1px solid #383838; border-radius: 12px;
        padding: 2px 9px; font-size: 11px; font-weight: 600;
        cursor: pointer; transition: all 0.12s;
      }}
      .qp-pill:hover, .qp-pill.selected {{
        background: #3ecf8e; color: #000; border-color: #3ecf8e;
      }}
      .qp-stage {{
        position: relative;
        width: 100%; height: 560px; min-height: 560px;
        background: #0d0d0d;
        overflow: hidden;
        cursor: grab;
      }}
      .qp-stage.dragging {{ cursor: grabbing; }}
      canvas#mainCanvas {{ width: 100%; height: 560px; display: block; }}
      .qp-minimap-box {{
        position: absolute; top: 12px; right: 12px;
        background: rgba(20, 20, 20, 0.88);
        border: 1px solid #444; border-radius: 6px;
        padding: 4px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.6);
      }}
      canvas#miniCanvas {{ display: block; cursor: crosshair; border-radius: 3px; }}
      .qp-hud {{
        position: absolute; bottom: 12px; left: 12px;
        background: rgba(20, 20, 20, 0.88);
        border: 1px solid #383838; border-radius: 6px;
        padding: 6px 11px; font-size: 11.5px; color: #ddd;
        pointer-events: none;
        line-height: 1.45;
      }}
      .qp-scale {{
        position: absolute; bottom: 12px; right: 12px;
        background: rgba(20, 20, 20, 0.88);
        border: 1px solid #383838; border-radius: 6px;
        padding: 5px 10px; font-size: 11px; color: #ddd;
        pointer-events: none; text-align: center;
      }}
      .qp-scale-bar {{
        height: 4px; background: #3ecf8e;
        margin-top: 3px; border: 1px solid #000;
      }}
    </style>
    </head>
    <body>
    <div class="qp-wrapper">
      <!-- Top QuPath Control Bar -->
      <div class="qp-toolbar">
        <button class="qp-btn" onclick="fitSlide()" title="Reset view to fit whole slide">Fit Slide</button>
        <button class="qp-btn" onclick="stepZoom(1/1.35)" title="Zoom Out">&minus;</button>
        <label class="qp-ctrl" style="font-weight:700; color:#3ecf8e;">
          Zoom:
          <input type="range" id="rngZoom" min="1" max="40" step="0.5" value="1" oninput="onZoomSlider(this.value)" style="width:110px;">
          <span id="lblZoom" style="min-width:38px; display:inline-block;">1.0x</span>
        </label>
        <button class="qp-btn" onclick="stepZoom(1.35)" title="Zoom In">+</button>
        <button class="qp-btn" onclick="setAbsZoom(2)">2x</button>
        <button class="qp-btn" onclick="setAbsZoom(5)">5x</button>
        <button class="qp-btn" onclick="setAbsZoom(10)">10x</button>
        <button class="qp-btn" onclick="setAbsZoom(20)">20x</button>

        <div class="qp-sep"></div>

        <label class="qp-ctrl">
          <input type="checkbox" id="chkMask" checked onchange="requestRender()"> Mask Fill
        </label>
        <label class="qp-ctrl">
          Opacity <input type="range" id="rngAlpha" min="0" max="1" step="0.05" value="{default_alpha}" oninput="requestRender()">
        </label>
        <label class="qp-ctrl">
          <input type="checkbox" id="chkContours" checked onchange="requestRender()"> Glom Boundaries &amp; IDs
        </label>
        <label class="qp-ctrl">
          <input type="checkbox" id="chkHighRes" checked onchange="requestRender()"> High-Res Slide &amp; Crops
        </label>
        <label class="qp-ctrl">
          <input type="checkbox" id="chkNuclei" checked onchange="requestRender()"> Nuclei Dots:
          <select id="selNucModel" onchange="requestRender()">
            <option value="active">Active Model</option>
            <option value="sd">StarDist</option>
            <option value="cv">CellViT</option>
          </select>
        </label>
      </div>

      <!-- Quick-Jump Glomerulus Bar -->
      <div class="qp-glom-bar" id="glomBar">
        <span style="color:#3ecf8e; font-weight:700; margin-right:4px;">Quick Jump to Glomerulus:</span>
      </div>

      <!-- Main Interactive Canvas + Mini-Map + HUD -->
      <div class="qp-stage" id="stage">
        <canvas id="mainCanvas"></canvas>
        <div class="qp-minimap-box">
          <canvas id="miniCanvas" width="180" height="130"></canvas>
        </div>
        <div class="qp-hud" id="hudBox">
          Drag with mouse to pan &bull; Scroll wheel to zoom at cursor &bull; Click any Glomerulus to inspect
        </div>
        <div class="qp-scale">
          <div id="scaleLabel">100 &micro;m</div>
          <div class="qp-scale-bar" id="scaleBar" style="width: 80px;"></div>
        </div>
      </div>
    </div>

    <script>
      const WSI_W = {int(wsi_w)};
      const WSI_H = {int(wsi_h)};
      const MPP = {float(mpp)};
      const GLOMS = {gloms_json};
      const TISSUE_TILES = {tissue_tiles_json};

      const stage = document.getElementById('stage');
      const canvas = document.getElementById('mainCanvas');
      const ctx = canvas.getContext('2d');
      const miniCanvas = document.getElementById('miniCanvas');
      const miniCtx = miniCanvas.getContext('2d');
      const hudBox = document.getElementById('hudBox');
      const glomBar = document.getElementById('glomBar');

      // Load slide overview & mask images
      const slideImg = new Image();
      const maskImg = new Image();
      let slideLoaded = false;
      let maskLoaded = false;

      slideImg.onload = () => {{ slideLoaded = true; fitSlide(); }};
      slideImg.src = "{slide_data_url}";

      const maskUrl = "{mask_data_url}";
      if (maskUrl) {{
        maskImg.onload = () => {{ maskLoaded = true; requestRender(); }};
        maskImg.src = maskUrl;
      }}

      // Preload high-resolution non-glass tissue tiles covering the entire slide
      TISSUE_TILES.forEach((t) => {{
        t.loaded = false;
        if (t.url) {{
          const tim = new Image();
          tim.onload = () => {{
            t.img = tim;
            t.loaded = true;
            requestRender();
          }};
          tim.src = t.url;
        }}
      }});

      // Preload full-resolution glomerulus crops for crystal-clear zoom
      const glomImages = {{}};
      GLOMS.forEach((g, idx) => {{
        if (g.crop_url) {{
          const im = new Image();
          im.onload = () => {{ glomImages[g.gid] = im; requestRender(); }};
          im.src = g.crop_url;
        }}
        // Populate Quick-Jump pill button
        const pill = document.createElement('span');
        pill.className = 'qp-pill';
        pill.id = 'pill-' + g.gid;
        pill.textContent = g.label + ' (' + Math.round(g.area_um2) + ' µm²)';
        pill.onclick = () => focusGlom(idx);
        glomBar.appendChild(pill);
      }});
      if (GLOMS.length === 0) {{
        const msg = document.createElement('span');
        msg.style.color = '#888';
        msg.textContent = 'Run SegFormer Segmentation below to detect glomeruli and unlock high-res glomerulus jump targets.';
        glomBar.appendChild(msg);
      }}

      // Viewport transform state: screen_x = slide_x * scale + offsetX
      let scale = 1.0;
      let baseFitScale = 1.0;
      let offsetX = 0;
      let offsetY = 0;
      let selectedGlomIdx = -1;
      let cursorSlideX = Math.round(WSI_W / 2);
      let cursorSlideY = Math.round(WSI_H / 2);

      function resizeCanvas() {{
        const rect = stage.getBoundingClientRect();
        const w = Math.max(rect.width || window.innerWidth || 920, 320);
        const h = Math.max(rect.height || 560, 400);
        if (canvas.width !== w || canvas.height !== h) {{
          canvas.width = w;
          canvas.height = h;
          if (baseFitScale <= 0 || scale <= 0) {{
            fitSlide();
            return;
          }}
        }}
        requestRender();
      }}
      window.addEventListener('resize', resizeCanvas);
      if (window.ResizeObserver) {{
        new ResizeObserver(() => resizeCanvas()).observe(stage);
      }}

      function fitSlide() {{
        const rect = stage.getBoundingClientRect();
        canvas.width = Math.max(rect.width || window.innerWidth || 920, 320);
        canvas.height = Math.max(rect.height || 560, 400);
        const pad = 20;
        const sx = Math.max(100, canvas.width - pad * 2) / Math.max(1, WSI_W);
        const sy = Math.max(100, canvas.height - pad * 2) / Math.max(1, WSI_H);
        baseFitScale = Math.max(1e-5, Math.min(sx, sy));
        scale = baseFitScale;
        offsetX = (canvas.width - WSI_W * scale) / 2;
        offsetY = (canvas.height - WSI_H * scale) / 2;
        selectedGlomIdx = -1;
        updatePillHighlight();
        requestRender();
      }}
      setTimeout(() => {{ if (slideLoaded) fitSlide(); }}, 120);

      function onZoomSlider(val) {{
        const mult = parseFloat(val) || 1.0;
        setAbsZoom(mult);
      }}

      function setAbsZoom(mult) {{
        const centerScreenX = canvas.width / 2;
        const centerScreenY = canvas.height / 2;
        zoomAtPoint(centerScreenX, centerScreenY, (baseFitScale * mult) / scale);
      }}

      function stepZoom(factor) {{
        zoomAtPoint(canvas.width / 2, canvas.height / 2, factor);
      }}

      function zoomAtPoint(screenX, screenY, factor) {{
        const newScale = Math.max(baseFitScale * 0.4, Math.min(baseFitScale * 60.0, scale * factor));
        const actualFactor = newScale / scale;
        offsetX = screenX - (screenX - offsetX) * actualFactor;
        offsetY = screenY - (screenY - offsetY) * actualFactor;
        scale = newScale;
        requestRender();
      }}

      function focusGlom(idx) {{
        if (idx < 0 || idx >= GLOMS.length) return;
        selectedGlomIdx = idx;
        updatePillHighlight();
        const g = GLOMS[idx];
        const cx = g.x + g.w / 2;
        const cy = g.y + g.h / 2;
        const targetSpan = Math.max(g.w, g.h) * 2.2;
        scale = Math.min(baseFitScale * 45.0, Math.min(canvas.width, canvas.height) / targetSpan);
        offsetX = canvas.width / 2 - cx * scale;
        offsetY = canvas.height / 2 - cy * scale;
        requestRender();
      }}

      function updatePillHighlight() {{
        GLOMS.forEach((g, i) => {{
          const el = document.getElementById('pill-' + g.gid);
          if (el) {{
            if (i === selectedGlomIdx) el.classList.add('selected');
            else el.classList.remove('selected');
          }}
        }});
      }}

      // Mouse drag panning & wheel zooming
      let isDragging = false;
      let dragStartX = 0;
      let dragStartY = 0;
      let movedDuringDrag = false;

      canvas.addEventListener('mousedown', (e) => {{
        if (e.button !== 0) return;
        isDragging = true;
        movedDuringDrag = false;
        dragStartX = e.clientX - offsetX;
        dragStartY = e.clientY - offsetY;
        stage.classList.add('dragging');
      }});

      window.addEventListener('mousemove', (e) => {{
        const rect = canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        if (mx >= 0 && my >= 0 && mx <= canvas.width && my <= canvas.height) {{
          cursorSlideX = Math.max(0, Math.min(WSI_W, Math.round((mx - offsetX) / scale)));
          cursorSlideY = Math.max(0, Math.min(WSI_H, Math.round((my - offsetY) / scale)));
        }}
        if (!isDragging) {{
          updateHUD();
          return;
        }}
        movedDuringDrag = true;
        offsetX = e.clientX - dragStartX;
        offsetY = e.clientY - dragStartY;
        requestRender();
      }});

      window.addEventListener('mouseup', (e) => {{
        if (!isDragging) return;
        isDragging = false;
        stage.classList.remove('dragging');
        // If user clicked without dragging, check if they clicked inside a glomerulus box
        if (!movedDuringDrag) {{
          const rect = canvas.getBoundingClientRect();
          const sx = (e.clientX - rect.left - offsetX) / scale;
          const sy = (e.clientY - rect.top - offsetY) / scale;
          for (let i = 0; i < GLOMS.length; i++) {{
            const g = GLOMS[i];
            if (sx >= g.x && sx <= g.x + g.w && sy >= g.y && sy <= g.y + g.h) {{
              selectedGlomIdx = i;
              updatePillHighlight();
              requestRender();
              break;
            }}
          }}
        }}
      }});

      canvas.addEventListener('dblclick', (e) => {{
        const rect = canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        const sx = (mx - offsetX) / scale;
        const sy = (my - offsetY) / scale;
        for (let i = 0; i < GLOMS.length; i++) {{
          const g = GLOMS[i];
          if (sx >= g.x && sx <= g.x + g.w && sy >= g.y && sy <= g.y + g.h) {{
            focusGlom(i);
            return;
          }}
        }}
        zoomAtPoint(mx, my, 2.0);
      }});

      canvas.addEventListener('wheel', (e) => {{
        e.preventDefault();
        const rect = canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        const factor = e.deltaY < 0 ? 1.18 : (1 / 1.18);
        zoomAtPoint(mx, my, factor);
      }}, {{ passive: false }});

      // Mini-map click/drag navigation
      let miniDragging = false;
      function jumpFromMiniMap(e) {{
        const rect = miniCanvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        const mScale = Math.min(miniCanvas.width / WSI_W, miniCanvas.height / WSI_H);
        const mOffX = (miniCanvas.width - WSI_W * mScale) / 2;
        const mOffY = (miniCanvas.height - WSI_H * mScale) / 2;
        const targetSlideX = (mx - mOffX) / mScale;
        const targetSlideY = (my - mOffY) / mScale;
        offsetX = canvas.width / 2 - targetSlideX * scale;
        offsetY = canvas.height / 2 - targetSlideY * scale;
        requestRender();
      }}
      miniCanvas.addEventListener('mousedown', (e) => {{ miniDragging = true; jumpFromMiniMap(e); }});
      window.addEventListener('mousemove', (e) => {{ if (miniDragging) jumpFromMiniMap(e); }});
      window.addEventListener('mouseup', () => {{ miniDragging = false; }});

      let renderPending = false;
      function requestRender() {{
        if (!renderPending) {{
          renderPending = true;
          requestAnimationFrame(render);
        }}
      }}

      function updateHUD() {{
        const relZoomNum = Math.max(0.5, scale / Math.max(1e-5, baseFitScale));
        const relZoom = relZoomNum.toFixed(1);
        const rngZ = document.getElementById('rngZoom');
        const lblZ = document.getElementById('lblZoom');
        if (rngZ) rngZ.value = Math.min(40, Math.max(1, relZoomNum));
        if (lblZ) lblZ.textContent = relZoom + 'x';
        let html = `<b>Zoom:</b> ${{relZoom}}x &nbsp;|&nbsp; <b>Cursor (Full-Res):</b> X=${{cursorSlideX}}, Y=${{cursorSlideY}} px`;
        if (selectedGlomIdx >= 0 && selectedGlomIdx < GLOMS.length) {{
          const g = GLOMS[selectedGlomIdx];
          let countsStr = `Nuclei: ${{g.nuclei_count}} (Density: ${{g.density}})`;
          if (g.sd_count !== null && g.cv_count !== null) {{
            countsStr = `StarDist: ${{g.sd_count}} | CellViT: ${{g.cv_count}}`;
          }}
          html += `<br><span style="color:#3ecf8e; font-weight:700;">Selected ${{g.label}}:</span> Area: ${{g.area_um2}} &micro;m&sup2; &bull; Box: [${{g.x}}, ${{g.y}}, ${{g.w}}&times;${{g.h}} px] &bull; ${{countsStr}}`;
        }}
        hudBox.innerHTML = html;

        // Update physical scale bar
        const targetPx = 90;
        const umPerScreenPx = MPP / scale;
        const rawUm = targetPx * umPerScreenPx;
        const niceSteps = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000];
        let chosenUm = niceSteps[0];
        for (const st of niceSteps) {{
          if (rawUm >= st * 0.65) chosenUm = st;
        }}
        const barPx = Math.max(25, Math.min(160, Math.round(chosenUm / umPerScreenPx)));
        document.getElementById('scaleBar').style.width = barPx + 'px';
        document.getElementById('scaleLabel').innerHTML = chosenUm >= 1000 ? (chosenUm/1000) + ' mm' : chosenUm + ' &micro;m';
      }}

      function render() {{
        renderPending = false;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        if (!slideLoaded) return;

        ctx.save();
        ctx.translate(offsetX, offsetY);
        ctx.scale(scale, scale);

        // 1. Draw Whole-Slide Overview
        ctx.drawImage(slideImg, 0, 0, WSI_W, WSI_H);

        // 2. Draw High-Resolution Non-Glass Tissue Tiles across the ENTIRE slide
        //    (Frustum-culled to visible viewport for smooth 60 FPS zooming & panning)
        const showHighRes = document.getElementById('chkHighRes').checked;
        if (showHighRes) {{
          const viewLeft = -offsetX / scale;
          const viewTop = -offsetY / scale;
          const viewRight = (canvas.width - offsetX) / scale;
          const viewBottom = (canvas.height - offsetY) / scale;

          for (let i = 0; i < TISSUE_TILES.length; i++) {{
            const t = TISSUE_TILES[i];
            if (!t.loaded || !t.img) continue;
            if (t.x + t.w < viewLeft || t.x > viewRight || t.y + t.h < viewTop || t.y > viewBottom) continue;
            ctx.drawImage(t.img, t.x, t.y, t.w, t.h);
          }}

          // Also draw full Level-0 Glomerulus Crops when available after segmentation
          for (const g of GLOMS) {{
            if (g.x + g.w < viewLeft || g.x > viewRight || g.y + g.h < viewTop || g.y > viewBottom) continue;
            const gim = glomImages[g.gid];
            if (gim) {{
              ctx.drawImage(gim, g.x, g.y, g.w, g.h);
            }}
          }}
        }}

        // 3. Draw Segmentation Mask Overlay
        const showMask = document.getElementById('chkMask').checked;
        const alpha = parseFloat(document.getElementById('rngAlpha').value || 0.4);
        if (showMask && maskLoaded && alpha > 0) {{
          ctx.save();
          ctx.globalAlpha = alpha;
          ctx.drawImage(maskImg, 0, 0, WSI_W, WSI_H);
          ctx.restore();
        }}

        // 4. Draw Exact Glomerulus Segmentation Boundaries & Labels
        const showContours = document.getElementById('chkContours').checked;
        if (showContours) {{
          const lineW = Math.max(1.5 / scale, 2.0);
          for (let i = 0; i < GLOMS.length; i++) {{
            const g = GLOMS[i];
            const isSel = (i === selectedGlomIdx);

            // Draw exact polygon contour
            ctx.strokeStyle = isSel ? '#00e5ff' : '#ffeb3b';
            ctx.lineWidth = isSel ? lineW * 1.5 : lineW;
            for (const ring of g.contours) {{
              ctx.beginPath();
              for (let k = 0; k < ring.length; k++) {{
                const px = g.x + ring[k][0];
                const py = g.y + ring[k][1];
                if (k === 0) ctx.moveTo(px, py);
                else ctx.lineTo(px, py);
              }}
              ctx.closePath();
              ctx.stroke();
            }}

            // Draw subtle bounding box if selected
            if (isSel) {{
              ctx.strokeStyle = '#3ecf8e';
              ctx.lineWidth = 1.5 / scale;
              ctx.strokeRect(g.x, g.y, g.w, g.h);
            }}

            // Draw Glomerulus Label Tag
            const fontSize = Math.max(11 / scale, 14);
            ctx.font = `bold ${{fontSize}}px sans-serif`;
            const tag = g.label;
            ctx.fillStyle = isSel ? '#00e5ff' : '#3ecf8e';
            ctx.strokeStyle = '#000';
            ctx.lineWidth = Math.max(2.5 / scale, 2);
            ctx.strokeText(tag, g.x + 4 / scale, g.y - 5 / scale);
            ctx.fillText(tag, g.x + 4 / scale, g.y - 5 / scale);
          }}
        }}

        // 5. Draw Detected Nuclei Centroids (when zoomed in or enabled)
        const showNuclei = document.getElementById('chkNuclei').checked;
        const nucMode = document.getElementById('selNucModel').value;
        if (showNuclei) {{
          const dotRadius = Math.max(2.2 / scale, 3.2);
          for (const g of GLOMS) {{
            let pts = g.active_pts;
            let fillCol = '#ffeb3b';
            if (nucMode === 'sd' && g.sd_pts && g.sd_pts.length > 0) {{
              pts = g.sd_pts;
              fillCol = '#2ecc71';
            }} else if (nucMode === 'cv' && g.cv_pts && g.cv_pts.length > 0) {{
              pts = g.cv_pts;
              fillCol = '#00e5ff';
            }}
            if (!pts || pts.length === 0) continue;
            ctx.fillStyle = fillCol;
            ctx.strokeStyle = '#000';
            ctx.lineWidth = Math.max(0.7 / scale, 0.8);
            for (let k = 0; k < pts.length; k++) {{
              const nx = g.x + pts[k][0];
              const ny = g.y + pts[k][1];
              ctx.beginPath();
              ctx.arc(nx, ny, dotRadius, 0, Math.PI * 2);
              ctx.fill();
              ctx.stroke();
            }}
          }}
        }}

        ctx.restore();

        // 6. Render Top-Right QuPath Mini-Map Overview
        miniCtx.clearRect(0, 0, miniCanvas.width, miniCanvas.height);
        const mScale = Math.min(miniCanvas.width / WSI_W, miniCanvas.height / WSI_H);
        const mOffX = (miniCanvas.width - WSI_W * mScale) / 2;
        const mOffY = (miniCanvas.height - WSI_H * mScale) / 2;
        miniCtx.drawImage(slideImg, mOffX, mOffY, WSI_W * mScale, WSI_H * mScale);
        if (showMask && maskLoaded) {{
          miniCtx.save();
          miniCtx.globalAlpha = 0.5;
          miniCtx.drawImage(maskImg, mOffX, mOffY, WSI_W * mScale, WSI_H * mScale);
          miniCtx.restore();
        }}

        // Viewport rectangle on Mini-Map
        const vx0 = (-offsetX / scale) * mScale + mOffX;
        const vy0 = (-offsetY / scale) * mScale + mOffY;
        const vw = (canvas.width / scale) * mScale;
        const vh = (canvas.height / scale) * mScale;
        miniCtx.strokeStyle = '#ff3b30';
        miniCtx.lineWidth = 2;
        miniCtx.strokeRect(vx0, vy0, vw, vh);

        updateHUD();
      }}
    </script>
    </body>
    </html>
    """
    return html


# ===================================================================
#  Theme Injection
# ===================================================================

def inject_theme():
    """Inject the Supabase-inspired dark theme."""
    st.markdown(
        """
        <style>
        .stApp {{ background-color: {bg}; color: {text}; }}
        header[data-testid="stHeader"] {{ background-color: {bg}; }}

        section[data-testid="stSidebar"] {{
            background-color: {surface};
            border-right: 1px solid {border};
        }}
        section[data-testid="stSidebar"] .stMarkdown p,
        section[data-testid="stSidebar"] .stMarkdown label,
        section[data-testid="stSidebar"] .stMarkdown span {{
            color: {text};
        }}

        div[data-testid="stMetric"] {{
            background-color: {surface};
            border: 1px solid {border};
            border-radius: 8px;
            padding: 12px 16px;
        }}
        div[data-testid="stMetric"] label {{
            color: {accent} !important;
            font-size: 0.85rem !important; font-weight: 600 !important;
        }}
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {{
            color: {text} !important; font-size: 1.5rem !important;
        }}

        .stButton > button {{
            background-color: {accent}; color: #000; border: none;
            border-radius: 6px; font-weight: 600; padding: 8px 18px;
        }}
        .stButton > button:hover {{
            background-color: {accent_dim}; color: #fff;
        }}
        .stDownloadButton > button {{
            background-color: {accent}; color: #000; border: none;
            border-radius: 6px; font-weight: 600;
        }}
        .stDownloadButton > button:hover {{
            background-color: {accent_dim}; color: #fff;
        }}

        .stTabs [data-baseweb="tab-list"] {{
            gap: 6px; border-bottom: 1px solid {border};
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: {surface}; border: 1px solid {border};
            border-radius: 6px 6px 0 0; color: {text};
            padding: 8px 18px; font-weight: 500;
        }}
        .stTabs [aria-selected="true"] {{
            background-color: {accent} !important; color: #000 !important;
            border-color: {accent} !important; font-weight: 700;
        }}

        .badge-ok {{
            display:inline-block; background:#122d1c;
            border:1px solid {accent}; border-radius:6px;
            padding:6px 12px; color:{accent};
            font-size:0.85rem; font-weight:600;
        }}
        .badge-warn {{
            display:inline-block; background:#2d2512;
            border:1px solid {warn}; border-radius:6px;
            padding:6px 12px; color:{warn}; font-size:0.85rem;
        }}
        hr {{ border-color: {border}; }}
        </style>
        """.format(**THEME),
        unsafe_allow_html=True,
    )


# ===================================================================
#  Main Application
# ===================================================================

def main():
    st.set_page_config(
        page_title="Glomerular Morphometry & Nuclear Profiling",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()

    # --- Header ---
    st.markdown(
        """
        <div style="display:flex; justify-content:space-between;
                     align-items:center; margin-bottom:8px;">
            <div>
                <h1 style="color:{text}; font-weight:700; margin:0;
                           font-size:1.8rem;">
                    Glomerular Morphometry &amp; Nuclear Profiling
                </h1>
                <p style="color:{accent}; font-size:0.95rem;
                          margin:2px 0 0 0; font-weight:500;">
                    SegFormer + CellViT &amp; StarDist End-to-End Pipeline
                </p>
            </div>
            <div>
                <span class="badge-ok">v2.5 &bull; Interactive Viewer + StarDist &amp; CellViT</span>
            </div>
        </div>
        <hr style="border-color:{border}; margin:4px 0 16px 0;">
        """.format(**THEME),
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------------
    #  Sidebar — WSI Path Selection
    # ---------------------------------------------------------------
    with st.sidebar:
        st.markdown(
            "<h3 style='color:{}; margin-top:0;'>WSI Selection</h3>".format(
                THEME["accent"]
            ),
            unsafe_allow_html=True,
        )

        # Auto-discover candidate WSI directories across workspace / mounted roots
        import glob as _glob
        _wsi_exts = (".tiff", ".tif", ".svs", ".ndpi", ".png", ".jpg", ".jpeg")
        _skip_dir_names = {
            "__pycache__", "core", "core-old", "CellViT", "hover_net",
            "stardist_finetune", "stardist_he_60_20_20", "stardist_he_finetuned",
            "guide_images", "final_result_report", "extracted_rsults_segformer",
        }

        def _has_wsi_files(d_path: str) -> bool:
            try:
                for entry in os.scandir(d_path):
                    if entry.is_file() and entry.name.lower().endswith(_wsi_exts):
                        return True
            except Exception:
                pass
            return False

        _search_roots = [
            TOOL_DIR,
            os.path.dirname(TOOL_DIR),
            os.path.abspath(os.path.join(TOOL_DIR, "../..")),
        ]
        _candidate_dirs = []
        _seen_dirs = set()

        # Always include TOOL_DIR and all direct user/data subdirectories inside TOOL_DIR
        for _root in _search_roots:
            if not os.path.isdir(_root):
                continue
            for _dirpath in [_root] + [
                os.path.join(_root, d) for d in sorted(os.listdir(_root))
                if os.path.isdir(os.path.join(_root, d))
                and not d.startswith((".", "__", "--"))
                and d not in _skip_dir_names
            ]:
                _abs_d = os.path.abspath(_dirpath)
                if _abs_d not in _seen_dirs and (
                    _abs_d == TOOL_DIR
                    or os.path.dirname(_abs_d) == TOOL_DIR
                    or _has_wsi_files(_abs_d)
                ):
                    _seen_dirs.add(_abs_d)
                    _candidate_dirs.append(_abs_d)
                # Also check 1 level deeper for nested dataset folders (e.g. Anushka/finaltest)
                try:
                    for _sub in sorted(os.listdir(_abs_d)):
                        if _sub.startswith((".", "__", "--")) or _sub in _skip_dir_names:
                            continue
                        _sub_abs = os.path.abspath(os.path.join(_abs_d, _sub))
                        if os.path.isdir(_sub_abs) and _sub_abs not in _seen_dirs and _has_wsi_files(_sub_abs):
                            _seen_dirs.add(_sub_abs)
                            _candidate_dirs.append(_sub_abs)
                except Exception:
                    pass

        if TOOL_DIR not in _candidate_dirs:
            _candidate_dirs.insert(0, TOOL_DIR)

        _dir_options = _candidate_dirs + ["Custom Directory Path..."]
        _selected_dir_choice = st.selectbox(
            "Select WSI Directory",
            _dir_options,
            index=0,
            key="wsi_dir_select",
            help="Choose a folder containing WSI / image files (.tiff, .tif, .svs, .ndpi, .png).",
        )
        if _selected_dir_choice == "Custom Directory Path...":
            active_wsi_dir = st.text_input(
                "Custom WSI Directory Path",
                value=TOOL_DIR,
                help="Enter the full folder path containing WSI or PNG files.",
            ).strip()
        else:
            active_wsi_dir = _selected_dir_choice

        # Discover all WSI / image files in the selected directory
        discovered = []
        if active_wsi_dir and os.path.isdir(active_wsi_dir):
            try:
                for entry in os.scandir(active_wsi_dir):
                    if entry.is_file() and entry.name.lower().endswith(_wsi_exts):
                        discovered.append(os.path.abspath(entry.path))
            except Exception:
                pass
        discovered = sorted(set(discovered))

        # Show discovered files in selected directory as dropdown first
        selected_discovered_path = ""
        if discovered:
            labels = [os.path.basename(f) for f in discovered]
            quick_idx = st.selectbox(
                f"Select WSI / Image ({len(labels)} found)",
                range(len(labels)),
                format_func=lambda i: labels[i],
                key=f"wsi_quick_select_{active_wsi_dir}",
            )
            selected_discovered_path = discovered[quick_idx]
        else:
            st.warning(f"No WSI / image files found in: {active_wsi_dir}")

        wsi_path_input = st.text_input(
            "WSI Path",
            value=selected_discovered_path,
            key=f"wsi_path_text_{selected_discovered_path}",
            help="Full path to the whole-slide image (.tiff, .tif, .svs, .png) on disk.",
        )

        st.markdown(
            "<hr style='border-color:{}; margin:8px 0;'>".format(THEME["border"]),
            unsafe_allow_html=True,
        )

        # Resolution (extracted directly from WSI metadata; warns clearly if a PNG lacks MPP metadata)
        detected_mpp = None
        if wsi_path_input and os.path.isfile(wsi_path_input.strip()):
            try:
                detected_mpp, _ = extract_micron_per_pixel(wsi_path_input.strip())
            except Exception:
                detected_mpp = None

        st.markdown(
            "<p style='color:{}; font-weight:600;'>Resolution (Micron/Pixel — from WSI Metadata)"
            "</p>".format(THEME["text"]),
            unsafe_allow_html=True,
        )
        if detected_mpp is None and wsi_path_input and os.path.isfile(wsi_path_input.strip()):
            st.warning("This file (e.g. PNG) has no embedded MPP metadata tag. Enter the known Micron/Pixel below (or select a .tiff WSI):")
        mpp_val = st.number_input(
            "Micron per pixel",
            min_value=0.0001, max_value=100.0,
            value=float(detected_mpp) if detected_mpp is not None else 0.1719,
            step=0.0001, format="%.4f",
            label_visibility="collapsed",
            key=f"mpp_input_{os.path.basename(wsi_path_input.strip()) if wsi_path_input else 'none'}",
        )

        # SegFormer weights path
        st.markdown(
            "<hr style='border-color:{}; margin:8px 0;'>".format(THEME["border"]),
            unsafe_allow_html=True,
        )
        segformer_weights = st.text_input(
            "SegFormer Weights Path",
            value=DEFAULT_SEGFORMER_WEIGHTS,
            help="Path to best_segformer.pth checkpoint.",
        )

        # CellViT & StarDist weights and settings
        st.markdown(
            "<p style='color:{}; font-weight:600; margin-bottom:4px;'>Nuclei Profiling Settings</p>".format(THEME["text"]),
            unsafe_allow_html=True,
        )
        sidebar_model_default = st.selectbox(
            "Default Nuclei Counting Model",
            ["Compare Both Side-by-Side", "StarDist (Star-Convex CNN)", "CellViT (Vision Transformer)"],
            index=0,
            help="Choose StarDist, CellViT, or run both side-by-side in Tab 3.",
        )
        cellvit_weights = st.text_input(
            "CellViT Weights Path",
            value=DEFAULT_CELLVIT_WEIGHTS,
            help="Path to cellvit_sam_binary_best.pth (fine-tuned CellViT-SAM-H).",
        )
        cellvit_zoom = st.number_input(
            "CellViT zoom factor",
            min_value=0.5, max_value=4.0,
            value=float(CELLVIT_ZOOM_FACTOR), step=0.25,
            help="Upscale glomerulus crops before CellViT (1.0 = native).",
        )

        stardist_model_name = st.text_input(
            "StarDist Model Name",
            value=DEFAULT_STARDIST_MODEL_NAME,
            help="Name of StarDist model folder in TOOL directory (e.g. stardist_he_finetuned).",
        )
        stardist_zoom = st.number_input(
            "StarDist zoom factor",
            min_value=0.5, max_value=4.0,
            value=float(DEFAULT_ZOOM_FACTOR), step=0.25,
            help="StarDist input scale (1.0 = normal/native resolution).",
        )

        # Patient & Clinical Metadata (for Mahalanobis Assessment Report)
        st.markdown(
            "<hr style='border-color:{}; margin:8px 0;'>".format(THEME["border"]),
            unsafe_allow_html=True,
        )
        meta_files_found = sorted(
            _glob.glob(os.path.join(TOOL_DIR, "metadata*.txt"))
            + _glob.glob(os.path.join(TOOL_DIR, "metadata*.json"))
        )
        default_meta_path = meta_files_found[0] if meta_files_found else os.path.join(TOOL_DIR, "metadata-24352.txt")

        # Auto-detect number of specimens (serial section clusters) and cores on the selected WSI
        auto_num_specimens = 1
        auto_num_cores = 1
        if wsi_path_input and os.path.isfile(wsi_path_input.strip()):
            _spec_cache = st.session_state.get("_spec_cache", {})
            _wsi_k = wsi_path_input.strip()
            if _wsi_k not in _spec_cache:
                _spec_cache[_wsi_k] = count_specimens_from_wsi_path(_wsi_k)
                st.session_state["_spec_cache"] = _spec_cache
            auto_num_specimens, auto_num_cores = _spec_cache[_wsi_k]

        with st.expander("Patient & Case Metadata (Report)", expanded=True):
            metadata_file_input = st.text_input(
                "Metadata File Path",
                value=default_meta_path if os.path.exists(default_meta_path) else "N/A",
                help="Path to patient metadata file (e.g. ./metadata-24352.txt).",
            )
            parsed_defaults = parse_patient_metadata(
                metadata_file=metadata_file_input,
                wsi_path=wsi_path_input,
            )
            _wsi_key_sfx = os.path.basename(wsi_path_input.strip()) if wsi_path_input else "none"
            patient_hospital_id = st.text_input("Hospital ID", value=parsed_defaults["hospital_id"])
            patient_case_id = st.text_input("Case ID", value=parsed_defaults["case_id"])
            patient_age = st.text_input("Age", value=parsed_defaults["age"])
            patient_sex = st.text_input("Sex", value=parsed_defaults["sex"])
            patient_num_specimens = st.number_input(
                "Number of Specimens (Auto-Detected from WSI)",
                min_value=1,
                max_value=50,
                value=int(auto_num_specimens),
                step=1,
                key=f"num_specimens_{_wsi_key_sfx}",
                help="Number of biopsy specimen section mounts detected on this slide. Used to calculate Average Glomeruli per Specimen.",
            )
            default_cores_str = (
                parsed_defaults["num_cores"]
                if (parsed_defaults["num_cores"] and parsed_defaults["num_cores"] != "N/A")
                else str(auto_num_cores)
            )
            patient_num_cores = st.text_input(
                "Number of Cores",
                value=default_cores_str,
                key=f"num_cores_{_wsi_key_sfx}",
            )
            report_output_dir = st.text_input(
                "Report Output Directory",
                value=DEFAULT_FINAL_REPORT_DIR,
                help="Directory where GeoJSON, CSVs, scatter plot PNG, and text report are saved.",
            )

    # ---------------------------------------------------------------
    #  Validate WSI path & extract metadata
    # ---------------------------------------------------------------
    wsi_path = wsi_path_input.strip() if wsi_path_input else None

    if not wsi_path or not os.path.isfile(wsi_path):
        st.info(
            "Enter or select a valid .tiff WSI path in the sidebar to begin."
        )
        return

    # Clear results when the WSI changes
    if st.session_state.get("_current_wsi") != wsi_path:
        for key in ["seg_mask", "seg_heatmap", "glom_crops",
                     "glomeruli", "profiling_done", "mpp_extracted",
                     "wsi_thumbnail", "wsi_tissue_tiles",
                     "profiling_stats", "comparison_stats", "active_model_name",
                     "mahal_outputs", "wsi_geojson_path"]:
            st.session_state.pop(key, None)
        st.session_state["_current_wsi"] = wsi_path

    # Extract MPP from OME metadata
    if "mpp_extracted" not in st.session_state:
        try:
            auto_mpp, is_ome = extract_micron_per_pixel(wsi_path)
            if is_ome:
                mpp_val = auto_mpp
        except Exception:
            pass
        st.session_state["mpp_extracted"] = mpp_val

    # Ensure existing glomeruli in session_state have normalized area_um2 & model_results
    if "glomeruli" in st.session_state and st.session_state["glomeruli"]:
        _normalize_glomeruli_state(st.session_state["glomeruli"], mpp_val)

    # ---------------------------------------------------------------
    #  Tabs
    # ---------------------------------------------------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Segmentation & Interactive Viewer",
        "2. Glomeruli Gallery",
        "3. Nuclei Analysis",
        "4. Mahalanobis Classification & Graph",
        "5. Clinical Assessment Report",
    ])

    # ===================================================================
    #  TAB 1 — SegFormer Segmentation & Interactive QuPath Viewer
    # ===================================================================
    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("WSI File", os.path.basename(wsi_path))
        with c2:
            st.metric("Resolution", "{:.4f} \u00b5m/px".format(mpp_val))
        with c3:
            st.metric("Specimens on Slide", "{}".format(int(patient_num_specimens)))
        with c4:
            st.metric("Path", os.path.dirname(wsi_path))

        # --- Load WSI Overview + High-Resolution Pyramid Tissue Tiles ---
        if "wsi_thumbnail" not in st.session_state or "wsi_tissue_tiles" not in st.session_state:
            with st.spinner("Loading high-resolution WSI pyramid & non-glass tissue tiles for viewer..."):
                try:
                    thumb, (wsi_w, wsi_h), tissue_tiles = load_wsi_pyramid_and_tissue_tiles(
                        wsi_path=wsi_path,
                        overview_px=2048,
                        highres_target_px=16000,
                        tile_px=1024,
                    )
                    st.session_state["wsi_thumbnail"] = thumb
                    st.session_state["wsi_dims"] = (wsi_w, wsi_h)
                    st.session_state["wsi_tissue_tiles"] = tissue_tiles
                except Exception as e:
                    st.warning("Could not generate WSI overview: {}".format(e))

        preview_slot = st.container()

        st.markdown(
            "<hr style='border-color:{}; margin:12px 0;'>".format(THEME["border"]),
            unsafe_allow_html=True,
        )

        btn_segment = st.button(
            "\u25b6  Run SegFormer Segmentation",
            key="btn_segment",
        )

        if btn_segment:
            if not os.path.isfile(segformer_weights):
                st.error(
                    "SegFormer weights not found at: {}".format(segformer_weights)
                )
                return

            progress_bar = st.progress(0, text="Starting SegFormer inference...")

            def seg_progress(step, total, skipped):
                pct = step / total
                progress_bar.progress(
                    pct,
                    text="Tile {}/{} (skipped {} glass tiles)".format(
                        step, total, skipped
                    ),
                )

            with st.spinner("Running SegFormer WSI inference..."):
                try:
                    mask, heatmap, crops = run_segformer_inference(
                        wsi_path=wsi_path,
                        weights_path=segformer_weights,
                        progress_cb=seg_progress,
                    )
                    st.session_state["seg_mask"] = mask
                    st.session_state["seg_heatmap"] = heatmap
                    st.session_state["glom_crops"] = crops

                    glomeruli = extract_glomeruli_from_crops(crops, mpp_val)
                    _normalize_glomeruli_state(glomeruli, mpp_val)
                    st.session_state["glomeruli"] = glomeruli
                    st.session_state["profiling_done"] = False

                    # Automatically convert WSI-level segmentation mask to GeoJSON
                    wsi_base_seg = os.path.splitext(os.path.basename(wsi_path))[0]
                    os.makedirs(report_output_dir, exist_ok=True)
                    geojson_out = os.path.join(report_output_dir, f"{wsi_base_seg}_segformer_mask.geojson")
                    export_glomeruli_to_geojson(glomeruli, geojson_out)
                    st.session_state["wsi_geojson_path"] = geojson_out

                    progress_bar.empty()
                    st.success(
                        "Segmentation complete! Found {} glomeruli & exported WSI GeoJSON to {}. Use the interactive viewer above to pan, scroll-zoom, or click any glomerulus.".format(
                            len(glomeruli), geojson_out
                        )
                    )
                except Exception as e:
                    progress_bar.empty()
                    st.error("Segmentation failed: {}".format(e))
                    import traceback
                    st.code(traceback.format_exc())

        # Show mask & heatmap thumbnails below
        if "seg_mask" in st.session_state:
            st.markdown(
                "<h4 style='color:{};'>Segmentation Overview Maps</h4>".format(
                    THEME["text"]
                ),
                unsafe_allow_html=True,
            )
            col_m, col_h = st.columns(2)

            mask_display = st.session_state["seg_mask"]
            disp_h = min(700, mask_display.shape[0])
            scale = disp_h / mask_display.shape[0]
            disp_w = int(mask_display.shape[1] * scale)
            stride = max(1, mask_display.shape[0] // (2 * disp_h))
            mask_thumb = cv2.resize(
                np.ascontiguousarray(mask_display[::stride, ::stride]),
                (disp_w, disp_h), interpolation=cv2.INTER_AREA,
            )

            with col_m:
                st.image(
                    mask_thumb,
                    caption="Stitched Binary Mask ({} glomeruli)".format(
                        len(st.session_state.get("glomeruli", []))
                    ),
                    use_container_width=True,
                )
            with col_h:
                heatmap = st.session_state["seg_heatmap"]
                heat_thumb = cv2.resize(heatmap, (disp_w, disp_h))
                st.image(
                    heat_thumb,
                    caption="Probability Heatmap",
                    use_container_width=True,
                )

        # --- Populate Interactive QuPath Slide Viewer ---
        with preview_slot:
            st.markdown(
                "<h4 style='color:{}; margin-bottom:4px;'>Interactive Whole-Slide Viewer (Smooth Mouse Drag Pan &amp; Wheel Zoom)</h4>".format(
                    THEME["text"]
                ),
                unsafe_allow_html=True,
            )
            if "wsi_thumbnail" in st.session_state:
                dims = st.session_state.get("wsi_dims", (1000, 1000))
                viewer_html = build_qupath_viewer_html(
                    thumb_rgb=st.session_state["wsi_thumbnail"],
                    wsi_w=dims[0],
                    wsi_h=dims[1],
                    mpp=mpp_val,
                    tissue_tiles=st.session_state.get("wsi_tissue_tiles"),
                    seg_mask=st.session_state.get("seg_mask"),
                    glomeruli=st.session_state.get("glomeruli"),
                    default_alpha=float(OVERLAY_DEFAULT_ALPHA),
                )
                components.html(viewer_html, height=685, scrolling=False)

    # ===================================================================
    #  TAB 2 — Glomeruli Gallery
    # ===================================================================
    with tab2:
        if "glomeruli" not in st.session_state:
            st.info("Run segmentation in Tab 1 first.")
        else:
            gloms = st.session_state["glomeruli"]
            st.markdown(
                "<h4 style='color:{};'>Extracted Glomeruli ({} total)</h4>".format(
                    THEME["text"], len(gloms)
                ),
                unsafe_allow_html=True,
            )

            n_cols = 6
            n_preview = min(len(gloms), 48)
            cols = st.columns(n_cols)
            for idx in range(n_preview):
                g = gloms[idx]
                with cols[idx % n_cols]:
                    st.image(
                        g.crop_rgb,
                        caption="G{} ({:.0f}\u00b5m\u00b2)".format(
                            g.gid, g.area_um2
                        ),
                        use_container_width=True,
                    )

            if len(gloms) > n_preview:
                st.caption(
                    "Showing first {} of {} glomeruli.".format(
                        n_preview, len(gloms)
                    )
                )

    # ===================================================================
    #  TAB 3 — Nuclear Profiling & Model Comparison (CellViT vs StarDist)
    # ===================================================================
    with tab3:
        st.markdown(
            "<h4 style='color:{}; margin-bottom:8px;'>Nuclear Detection &amp; Model Comparison (StarDist vs. CellViT)</h4>".format(THEME["text"]),
            unsafe_allow_html=True,
        )

        model_options = ["CellViT (Vision Transformer)", "StarDist (Star-Convex CNN)", "Compare Both Side-by-Side"]
        default_idx = model_options.index(sidebar_model_default) if sidebar_model_default in model_options else 2

        run_col1, run_col2, run_col3 = st.columns([2, 1, 1])
        with run_col1:
            model_choice = st.radio(
                "Select Architecture for Glomerulus Profiling:",
                model_options,
                index=default_idx,
                horizontal=True,
                key="profiling_model_choice",
            )

        if "glomeruli" not in st.session_state:
            st.info("Run SegFormer segmentation in Tab 1 first to extract glomeruli, then click 'Run Selected Pipeline' here.")
        else:
            gloms = st.session_state["glomeruli"]

            if "comparison_stats" not in st.session_state:
                st.session_state["comparison_stats"] = {}

            with run_col2:
                btn_run_profiling = st.button(
                    "\u25b6 Run Selected Pipeline",
                    key="btn_run_profiling",
                    use_container_width=True,
                )

            with run_col3:
                btn_reset_profiling = st.button(
                    "\u21bb Reset Profiling",
                    key="btn_reset_profiling",
                    use_container_width=True,
                )
                if btn_reset_profiling:
                    st.session_state["profiling_done"] = False
                    st.session_state.pop("profiling_stats", None)
                    st.session_state.pop("comparison_stats", None)
                    st.session_state.pop("mahal_outputs", None)
                    st.rerun()

            if btn_run_profiling:
                progress_bar = st.progress(0, text="Initializing nuclear detection...")

                def run_single_model(arch: str):
                    if arch == "CellViT":
                        progress_bar.progress(0.05, text="Loading CellViT (SAM-H) model & weights...")
                        def cv_cb(c, t, gid):
                            progress_bar.progress(c / t, text=f"CellViT: Glom {gid} ({c}/{t})")
                        return run_cellvit_profiling(
                            glomeruli=gloms,
                            weights_path=cellvit_weights,
                            zoom_factor=cellvit_zoom,
                            progress_cb=cv_cb,
                        )
                    else:
                        progress_bar.progress(0.05, text=f"Loading StarDist ({stardist_model_name})...")
                        def sd_cb(c, t, gid):
                            progress_bar.progress(c / t, text=f"StarDist: Glom {gid} ({c}/{t})")
                        return run_stardist_profiling(
                            glomeruli=gloms,
                            basedir=DEFAULT_STARDIST_BASEDIR,
                            model_name=stardist_model_name,
                            zoom_factor=stardist_zoom,
                            progress_cb=sd_cb,
                        )

                try:
                    if model_choice == "Compare Both Side-by-Side":
                        sd_stats = run_single_model("StarDist")
                        st.session_state["comparison_stats"]["StarDist"] = sd_stats

                        cv_stats = run_single_model("CellViT")
                        st.session_state["comparison_stats"]["CellViT"] = cv_stats

                        st.session_state["profiling_stats"] = cv_stats
                        st.session_state["active_model_name"] = "CellViT vs StarDist"
                    elif "CellViT" in model_choice:
                        cv_stats = run_single_model("CellViT")
                        st.session_state["comparison_stats"]["CellViT"] = cv_stats
                        st.session_state["profiling_stats"] = cv_stats
                        st.session_state["active_model_name"] = "CellViT"
                    else:
                        sd_stats = run_single_model("StarDist")
                        st.session_state["comparison_stats"]["StarDist"] = sd_stats
                        st.session_state["profiling_stats"] = sd_stats
                        st.session_state["active_model_name"] = "StarDist"

                    progress_bar.empty()
                    st.session_state["profiling_done"] = True
                    st.rerun()
                except Exception as e:
                    progress_bar.empty()
                    st.error(f"Inference failed: {e}")
                    import traceback
                    st.code(traceback.format_exc())

            # Display Benchmark Comparison Table if at least one model has run
            comp = st.session_state.get("comparison_stats", {})
            if comp:
                st.markdown(
                    "<h5 style='color:{}; margin-top:14px; margin-bottom:4px;'>Hardware Resource &amp; Performance Benchmark</h5>".format(THEME["accent"]),
                    unsafe_allow_html=True,
                )
                comp_rows = []
                for m_key, s in comp.items():
                    n_gloms = max(1, s.get("glomeruli", 1))
                    tot_s = s.get("inference_time_s", 0.0)
                    per_s = tot_s / n_gloms
                    fps = n_gloms / tot_s if tot_s > 0 else 0.0
                    comp_rows.append({
                        "Architecture": s.get("model", m_key),
                        "Device": s.get("device", "N/A"),
                        "Model Load (s)": round(s.get("load_time_s", 0.0), 2),
                        "Total Time (s)": round(tot_s, 2),
                        "Time / Glom (s)": round(per_s, 3),
                        "Throughput (Gloms/sec)": round(fps, 2),
                        "Host RAM (MB)": round(s.get("ram_mb", 0.0), 1),
                        "Peak GPU VRAM (MB)": round(s.get("vram_mb", 0.0), 1) if s.get("vram_mb", 0.0) > 0 else "0 (CPU)",
                    })
                st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

            if st.session_state.get("profiling_done"):
                has_both_models = any(
                    len(getattr(g, "model_results", {})) >= 2 for g in gloms
                )

                st.markdown(
                    "<h4 style='color:{}; margin-top:20px;'>3-Panel Visualisations "
                    "(Raw | Boundary | Nuclei Overlay)</h4>".format(
                        THEME["text"]
                    ),
                    unsafe_allow_html=True,
                )

                if has_both_models:
                    view_mode = st.radio(
                        "Visualisation Mode:",
                        ["Side-by-Side (StarDist vs CellViT)", "Single Model View"],
                        horizontal=True,
                        key="glom_view_mode",
                    )
                else:
                    view_mode = "Single Model View"

                g_labels = [
                    "Glom {:03d} (Area: {:.0f}\u00b5m\u00b2 | "
                    "StarDist: {} | CellViT: {})".format(
                        g.gid, g.area_um2,
                        getattr(g, "model_results", {}).get("StarDist", {}).get("nuclei_count", g.nuclei_count if g.nuclei_model.startswith("StarDist") else "-"),
                        getattr(g, "model_results", {}).get("CellViT", {}).get("nuclei_count", g.nuclei_count if g.nuclei_model == "CellViT" else "-"),
                    ) if has_both_models else
                    "Glom {:03d} (Area: {:.0f}\u00b5m\u00b2 | Nuclei: {} | Density: {:.1f} | Model: {})".format(
                        g.gid, g.area_um2, g.nuclei_count,
                        g.cellularity_density, getattr(g, "nuclei_model", "N/A")
                    )
                    for g in gloms
                ]
                sel_idx = st.selectbox(
                    "Select Glomerulus",
                    range(len(g_labels)),
                    format_func=lambda i: g_labels[i],
                    key="audit_sel",
                )
                target = gloms[sel_idx]

                m_res = getattr(target, "model_results", {})

                if view_mode == "Side-by-Side (StarDist vs CellViT)" and len(m_res) >= 2:
                    col_sd, col_cv = st.columns(2)
                    sd_info = m_res.get("StarDist", {})
                    cv_info = m_res.get("CellViT", {})

                    with col_sd:
                        st.markdown(
                            f"<p style='color:{THEME['accent']}; font-weight:700; margin-bottom:4px;'>"
                            f"StarDist (Star-Convex CNN) — Count: {sd_info.get('nuclei_count', 0)} | "
                            f"Density: {sd_info.get('cellularity_density', 0.0):.2f}</p>",
                            unsafe_allow_html=True,
                        )
                        if sd_info.get("panel_fig_bytes"):
                            st.image(sd_info["panel_fig_bytes"], use_container_width=True)

                    with col_cv:
                        st.markdown(
                            f"<p style='color:#5dade2; font-weight:700; margin-bottom:4px;'>"
                            f"CellViT (Vision Transformer) — Count: {cv_info.get('nuclei_count', 0)} | "
                            f"Density: {cv_info.get('cellularity_density', 0.0):.2f}</p>",
                            unsafe_allow_html=True,
                        )
                        if cv_info.get("panel_fig_bytes"):
                            st.image(cv_info["panel_fig_bytes"], use_container_width=True)
                else:
                    active_submodel = None
                    if len(m_res) > 1:
                        active_submodel = st.selectbox("Select Model Output to inspect:", list(m_res.keys()), key="submodel_sel")

                    chosen_info = m_res.get(active_submodel) if active_submodel else None
                    fig_bytes = chosen_info.get("panel_fig_bytes") if chosen_info else target.panel_fig_bytes

                    if fig_bytes:
                        st.image(fig_bytes, use_container_width=True)
                    else:
                        fig = make_3panel_figure(target)
                        st.pyplot(fig, use_container_width=True)

                if has_both_models:
                    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
                    mc1.metric("Glomerulus", "G{:03d}".format(target.gid))
                    mc2.metric("Area (\u00b5m\u00b2)", "{:.1f}".format(target.area_um2))
                    sd_c = m_res.get("StarDist", {}).get("nuclei_count", "-")
                    cv_c = m_res.get("CellViT", {}).get("nuclei_count", "-")
                    mc3.metric("StarDist Nuclei", sd_c)
                    mc4.metric("CellViT Nuclei", cv_c)
                    diff = (cv_c - sd_c) if (isinstance(cv_c, int) and isinstance(sd_c, int)) else 0
                    mc5.metric("Count Diff (\u0394)", diff)
                else:
                    mc1, mc2, mc3, mc4 = st.columns(4)
                    mc1.metric("Glomerulus", "G{:03d}".format(target.gid))
                    mc2.metric("Area (\u00b5m\u00b2)", "{:.1f}".format(target.area_um2))
                    mc3.metric("Nuclei Count", target.nuclei_count)
                    mc4.metric("Density", "{:.2f}".format(target.cellularity_density))

    # ===================================================================
    #  Shared Post-Nuclei Mahalanobis Classification Computation
    # ===================================================================
    mahal_bundle = None
    if st.session_state.get("profiling_done") and "glomeruli" in st.session_state:
        gloms = st.session_state["glomeruli"]
        _normalize_glomeruli_state(gloms, mpp_val)

        benchmarks = {}
        mahal_threshold = 5.991464547107979
        if os.path.isfile(BENCHMARKS_JSON):
            with open(BENCHMARKS_JSON, "r", encoding="utf-8") as bf:
                benchmarks = json.load(bf)
            if benchmarks:
                mahal_threshold = list(benchmarks.values())[0].get("chi2_threshold", mahal_threshold)

        wsi_base = os.path.splitext(os.path.basename(wsi_path))[0]
        os.makedirs(report_output_dir, exist_ok=True)
        geojson_path = st.session_state.get("wsi_geojson_path") or os.path.join(
            report_output_dir, f"{wsi_base}_segformer_mask.geojson"
        )
        if not os.path.isfile(geojson_path):
            export_glomeruli_to_geojson(gloms, geojson_path)
            st.session_state["wsi_geojson_path"] = geojson_path

        glom_records = []
        skipped_small = 0
        for idx, g in enumerate(gloms):
            mask_u8 = (g.crop_mask > 0).astype(np.uint8) * 255 if g.crop_mask is not None else None
            area_px = float(g.pixel_count)
            diameter_um = 0.0
            if mask_u8 is not None and np.any(mask_u8 > 0):
                cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    largest_cnt = max(cnts, key=cv2.contourArea)
                    c_area = float(cv2.contourArea(largest_cnt))
                    if c_area > 0:
                        area_px = c_area
                    _, radius = cv2.minEnclosingCircle(largest_cnt.astype(np.float32).reshape(-1, 2))
                    diameter_um = float(radius * 2.0 * mpp_val)

            if area_px < MIN_GLOM_AREA_PX:
                skipped_small += 1
                continue

            area_um2 = float(area_px * (mpp_val ** 2))
            if diameter_um <= 0.0 and area_um2 > 0:
                diameter_um = float(2.0 * np.sqrt(area_um2 / np.pi))

            m_res = getattr(g, "model_results", {}) or {}
            cv_info = m_res.get("CellViT", {})
            active_cells = int(cv_info.get("nuclei_count", g.nuclei_count))
            density_mm2 = (active_cells / area_um2) * 1e6 if area_um2 > 0 else 0.0

            if benchmarks:
                cls_label, mahal_d = classify_glom(diameter_um, density_mm2, benchmarks, mahal_threshold)
            else:
                cls_label, mahal_d = "Unclassified", 0.0

            g.diameter_um = round(diameter_um, 2)
            g.density_mm2 = round(density_mm2, 2)
            g.classification = cls_label
            g.mahal_dist = round(mahal_d, 4)

            glom_records.append({
                "glom_id": idx,
                "diameter_um": round(diameter_um, 2),
                "area_um2": round(area_um2, 2),
                "cell_count": active_cells,
                "density_mm2": round(density_mm2, 2),
                "classification": cls_label,
                "mahal_dist": round(mahal_d, 4),
            })

        mahal_bundle = save_all_classification_outputs(
            wsi_path=wsi_path,
            geojson_file=os.path.basename(geojson_path),
            mpp=mpp_val,
            glom_records=glom_records,
            skipped=skipped_small,
            benchmarks=benchmarks,
            threshold=mahal_threshold,
            output_dir=report_output_dir,
            hospital_id=patient_hospital_id,
            case_id=patient_case_id,
            age=patient_age,
            sex=patient_sex,
            num_cores=patient_num_cores,
            metadata_file=metadata_file_input,
            num_specimens=int(patient_num_specimens),
        )
        mahal_bundle["glom_records"] = glom_records
        mahal_bundle["benchmarks"] = benchmarks
        mahal_bundle["threshold"] = mahal_threshold
        mahal_bundle["geojson_path"] = geojson_path
        st.session_state["mahal_outputs"] = mahal_bundle

    # ===================================================================
    #  TAB 4 — Mahalanobis Classification & Scatter Plot
    # ===================================================================
    with tab4:
        if not st.session_state.get("profiling_done") or not mahal_bundle:
            st.info("Run Nuclear Profiling in Tab 3 first to generate the Mahalanobis classification and scatter plot.")
        else:
            glom_records = mahal_bundle["glom_records"]
            benchmarks = mahal_bundle["benchmarks"]
            mahal_threshold = mahal_bundle["threshold"]
            counts_cls = mahal_bundle["counts"]
            tot_g = mahal_bundle["total"]
            wsi_base = mahal_bundle["wsi"]

            st.markdown(
                "<h4 style='color:{}; margin-bottom:8px;'>Per-Glomerulus Mahalanobis Classification (\u03c7\u00b2 95% Confidence)</h4>".format(
                    THEME["text"]
                ),
                unsafe_allow_html=True,
            )

            n_spec_disp = int(mahal_bundle.get("num_specimens", patient_num_specimens))
            avg_glom_spec = float(tot_g) / float(max(1, n_spec_disp))

            mc_a, mc_s, mc_b, mc_c, mc_d = st.columns(5)
            mc_a.metric(
                "Total Glomeruli (Valid)",
                "{}".format(tot_g),
            )
            mc_s.metric(
                f"Avg / Specimen ({n_spec_disp} spec.)",
                "{:.2f}".format(avg_glom_spec),
            )
            mc_b.metric(
                "Normocellular (Normal / MCD)",
                "{} ({:.1f}%)".format(counts_cls["Normal / MCD"], 100.0 * counts_cls["Normal / MCD"] / max(1, tot_g)),
            )
            mc_c.metric(
                "Hypercellular",
                "{} ({:.1f}%)".format(counts_cls["Hypercellular"], 100.0 * counts_cls["Hypercellular"] / max(1, tot_g)),
            )
            mc_d.metric(
                "Other (Outlier)",
                "{} ({:.1f}%)".format(counts_cls["Other"], 100.0 * counts_cls["Other"] / max(1, tot_g)),
            )

            st.markdown(
                "<hr style='border-color:{}; margin:12px 0;'>".format(THEME["border"]),
                unsafe_allow_html=True,
            )

            # 1. Probability Density Graphs (a) Glomerular Tuft Diameter & (b) Cell Density (Figure 3.1 style)
            st.markdown(
                "<h4 style='color:{};'>Probability Density Distributions: (a) Glomerular Tuft Diameter &amp; (b) Cell Density</h4>".format(
                    THEME["text"]
                ),
                unsafe_allow_html=True,
            )
            kde_path = mahal_bundle.get("kde_plot_path", "")
            if kde_path and os.path.isfile(kde_path):
                st.image(
                    kde_path,
                    caption=f"{wsi_base}_probability_density.png",
                    use_container_width=True,
                )
                with open(kde_path, "rb") as kf:
                    st.download_button(
                        label="Download Probability Density Graphs (.png)",
                        data=kf.read(),
                        file_name=os.path.basename(kde_path),
                        mime="image/png",
                        key="dl_kde_png",
                    )
            else:
                fig_kde = make_probability_density_figure(glom_records, case_id=patient_case_id)
                st.pyplot(fig_kde, use_container_width=True)

            st.markdown(
                "<hr style='border-color:{}; margin:12px 0;'>".format(THEME["border"]),
                unsafe_allow_html=True,
            )

            # 2. Display saved scatter plot PNG (generated by classify_wsi_individual_patient_meta.py)
            st.markdown(
                "<h4 style='color:{};'>Mahalanobis 95% Confidence Ellipse Scatter Plot</h4>".format(
                    THEME["text"]
                ),
                unsafe_allow_html=True,
            )
            plot_col, info_col = st.columns([2, 1])
            with plot_col:
                if os.path.isfile(mahal_bundle["plot_path"]):
                    st.image(
                        mahal_bundle["plot_path"],
                        caption=f"{wsi_base}_classification_scatter.png",
                        use_container_width=True,
                    )
                else:
                    fig_mahal = make_mahalanobis_scatter_figure(glom_records, benchmarks, mahal_threshold)
                    st.pyplot(fig_mahal, use_container_width=True)
            with info_col:
                st.markdown(
                    "<h5 style='color:{};'>Reference Benchmarks</h5>".format(THEME["accent"]),
                    unsafe_allow_html=True,
                )
                for cat, bm in benchmarks.items():
                    disp_cat = "Normocellular" if "Normal" in cat else cat
                    st.markdown(
                        f"**{disp_cat}**  \n"
                        f"- Mean Diameter: `{bm['mean'][0]:.2f} \u00b5m`  \n"
                        f"- Mean Density: `{bm['mean'][1]:.2f} cells/mm\u00b2`  \n"
                        f"- \u03c7\u00b2 Threshold (95%): `{mahal_threshold:.3f}`"
                    )
                if os.path.isfile(mahal_bundle["plot_path"]):
                    with open(mahal_bundle["plot_path"], "rb") as pf:
                        st.download_button(
                            label="Download Scatter Plot (.png)",
                            data=pf.read(),
                            file_name=os.path.basename(mahal_bundle["plot_path"]),
                            mime="image/png",
                            key="dl_scatter_png",
                        )

            st.markdown(
                "<hr style='border-color:{}; margin:12px 0;'>".format(THEME["border"]),
                unsafe_allow_html=True,
            )

            # Per-Glomerulus Classification Table
            st.markdown(
                "<h4 style='color:{};'>Per-Glomerulus Classification Table</h4>".format(
                    THEME["text"]
                ),
                unsafe_allow_html=True,
            )
            per_glom_df = pd.DataFrame(glom_records)
            st.dataframe(per_glom_df, use_container_width=True, hide_index=True)

            # WSI Summary Table
            st.markdown(
                "<h4 style='color:{}; margin-top:12px;'>WSI Summary Table</h4>".format(
                    THEME["text"]
                ),
                unsafe_allow_html=True,
            )
            wsi_sum_df = pd.read_csv(mahal_bundle["summary_csv"])
            st.dataframe(wsi_sum_df, use_container_width=True, hide_index=True)

            # Download buttons for CSVs & GeoJSON
            dl_c1, dl_c2, dl_c3 = st.columns(3)
            with dl_c1:
                with open(mahal_bundle["per_glom_csv"], "rb") as f_pg:
                    st.download_button(
                        label="Download Per-Glom Classification CSV",
                        data=f_pg.read(),
                        file_name=os.path.basename(mahal_bundle["per_glom_csv"]),
                        mime="text/csv",
                        key="dl_per_glom_csv",
                    )
            with dl_c2:
                with open(mahal_bundle["summary_csv"], "rb") as f_ws:
                    st.download_button(
                        label="Download WSI Summary CSV",
                        data=f_ws.read(),
                        file_name=os.path.basename(mahal_bundle["summary_csv"]),
                        mime="text/csv",
                        key="dl_wsi_sum_csv",
                    )
            with dl_c3:
                if os.path.isfile(mahal_bundle["geojson_path"]):
                    with open(mahal_bundle["geojson_path"], "rb") as f_gj:
                        st.download_button(
                            label="Download WSI Mask GeoJSON",
                            data=f_gj.read(),
                            file_name=os.path.basename(mahal_bundle["geojson_path"]),
                            mime="application/geo+json",
                            key="dl_wsi_geojson",
                        )

    # ===================================================================
    #  TAB 5 — Clinical Assessment Report
    # ===================================================================
    with tab5:
        if not st.session_state.get("profiling_done") or not mahal_bundle:
            st.info("Complete the pipeline (Tabs 1-3) first to generate the Glomerular Morphometric Assessment Report.")
        else:
            st.markdown(
                "<h4 style='color:{};'>Glomerular Morphometric Assessment Report</h4>".format(
                    THEME["text"]
                ),
                unsafe_allow_html=True,
            )
            st.success(
                f"All classification outputs automatically saved to `{report_output_dir}`:\n"
                f"- `{os.path.basename(mahal_bundle['per_glom_csv'])}`\n"
                f"- `{os.path.basename(mahal_bundle['summary_csv'])}`\n"
                f"- `{os.path.basename(mahal_bundle['plot_path'])}`\n"
                f"- `{os.path.basename(mahal_bundle['report_path'])}`\n"
                f"- `{os.path.basename(mahal_bundle['geojson_path'])}`"
            )

            st.code(mahal_bundle["report_txt"], language="text")

            r_col1, r_col2 = st.columns(2)
            with r_col1:
                st.download_button(
                    label="Download Clinical Assessment Report (.txt)",
                    data=mahal_bundle["report_txt"].encode("utf-8"),
                    file_name=os.path.basename(mahal_bundle["report_path"]),
                    mime="text/plain",
                    key="dl_mahal_txt_report",
                )
            with r_col2:
                if os.path.isfile(mahal_bundle["plot_path"]):
                    with open(mahal_bundle["plot_path"], "rb") as pf:
                        st.download_button(
                            label="Download Classification Scatter Plot (.png)",
                            data=pf.read(),
                            file_name=os.path.basename(mahal_bundle["plot_path"]),
                            mime="image/png",
                            key="dl_mahal_scatter_tab5",
                        )


if __name__ == "__main__":
    main()
