"""
core/file_io.py
===============
WSI loading helpers.

Mirrors the I/O logic from  extract_wsi_glomeruli_segformer_gaussian_fast.py :
  openslide  →  tifffile (pre-load)  →  cv2.imread  fallback chain.

Also: OME-TIFF micron-per-pixel extraction.
"""

import os
import re
import struct
from typing import Tuple

import cv2
import numpy as np

try:
    import openslide
    HAS_OPENSLIDE = True
except ImportError:
    HAS_OPENSLIDE = False

try:
    import tifffile
    HAS_TIFFFILE = True
except ImportError:
    HAS_TIFFFILE = False


# ---------------------------------------------------------------------------
#  WSI Open / Read
# ---------------------------------------------------------------------------

def open_wsi(wsi_path: str):
    """
    Open a whole-slide image using the best available backend.

    Returns
    -------
    (wsi_obj, mode)
        wsi_obj : OpenSlide handle  OR  np.ndarray (H, W, 3)
        mode    : "openslide" | "cv2"
    """
    wsi_path = os.path.abspath(wsi_path)
    if not os.path.exists(wsi_path):
        raise FileNotFoundError(f"WSI not found: {wsi_path}")

    if HAS_OPENSLIDE:
        try:
            return openslide.OpenSlide(wsi_path), "openslide"
        except Exception:
            pass

    if HAS_TIFFFILE:
        try:
            tf = tifffile.TiffFile(wsi_path)
            img = tf.pages[0].asarray()
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
            return img, "cv2"
        except Exception:
            pass

    img = cv2.imread(wsi_path)
    if img is not None:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img, "cv2"

    raise RuntimeError(f"Cannot open WSI: {wsi_path}")


def get_wsi_dimensions(wsi_obj, mode: str) -> Tuple[int, int]:
    """Return (width, height) in pixels."""
    if mode == "openslide":
        return wsi_obj.dimensions  # (w, h)
    h, w = wsi_obj.shape[:2]
    return w, h


def read_wsi_patch_safe(wsi_obj, mode: str, x: int, y: int,
                        patch_size: int, wsi_w: int, wsi_h: int) -> np.ndarray:
    """
    Read a patch with safe boundary handling — pads with white (255)
    when the patch extends beyond the WSI edges.
    """
    x_read = max(0, x)
    y_read = max(0, y)
    x2_read = min(wsi_w, x + patch_size)
    y2_read = min(wsi_h, y + patch_size)
    w_read = x2_read - x_read
    h_read = y2_read - y_read

    if w_read <= 0 or h_read <= 0:
        return np.full((patch_size, patch_size, 3), 255, dtype=np.uint8)

    if mode == "openslide":
        region = wsi_obj.read_region(
            (int(x_read), int(y_read)), 0, (int(w_read), int(h_read))
        )
        sub = np.array(region.convert("RGB"))
    else:
        sub = wsi_obj[int(y_read):int(y2_read), int(x_read):int(x2_read)]

    canvas = np.full((patch_size, patch_size, 3), 255, dtype=np.uint8)
    paste_x = x_read - x
    paste_y = y_read - y
    canvas[paste_y:paste_y + h_read, paste_x:paste_x + w_read] = sub
    return canvas


def read_wsi_patch(wsi_obj, mode: str, x: int, y: int,
                   w: int, h: int) -> np.ndarray:
    """Read a rectangular patch (no boundary padding)."""
    if mode == "openslide":
        region = wsi_obj.read_region((int(x), int(y)), 0, (int(w), int(h)))
        return np.array(region.convert("RGB"))
    return wsi_obj[int(y):int(y + h), int(x):int(x + w)]


# ---------------------------------------------------------------------------
#  OME-TIFF Metadata
# ---------------------------------------------------------------------------

def _parse_rational(val) -> float:
    """Convert a TIFF rational tag value ((num, den), IFDRational, or float/str) to float."""
    if val is None:
        return 0.0
    if isinstance(val, (list, tuple)):
        if len(val) == 2 and isinstance(val[0], (int, float)) and not isinstance(val[0], (list, tuple)):
            return float(val[0]) / float(val[1]) if float(val[1]) != 0 else 0.0
        if len(val) >= 1:
            return _parse_rational(val[0])
    try:
        return float(val)
    except Exception:
        return 0.0


def _unit_to_um_factor(unit_val) -> float:
    """Convert TIFF ResolutionUnit value (2/inch or 3/cm) to microns per unit."""
    if unit_val is None:
        return 0.0
    if isinstance(unit_val, (list, tuple)) and len(unit_val) > 0:
        unit_val = unit_val[0]
    s = str(unit_val).lower()
    if "centimeter" in s or "cm" in s:
        return 10000.0
    if "inch" in s:
        return 25400.0
    try:
        u_int = int(unit_val)
        if u_int == 3:
            return 10000.0
        if u_int == 2:
            return 25400.0
    except Exception:
        pass
    return 0.0


def extract_micron_per_pixel(tiff_path: str) -> Tuple[float, bool]:
    """
    Extract micron-per-pixel (MPP) directly from WSI metadata:
      1. tifffile: OME-XML PhysicalSizeX, ImageDescription, or TIFF tags 282/296 (XResolution/ResolutionUnit)
      2. OpenSlide: PROPERTY_NAME_MPP_X or tiff.XResolution / tiff.ResolutionUnit
      3. PIL: tag_v2 / tag 270 (OME-XML) and 282/296 (XResolution/ResolutionUnit)
    """
    # 1. Check via tifffile (handles BigTIFF, pyramidal TIFF, and OME-TIFF)
    if HAS_TIFFFILE:
        try:
            with tifffile.TiffFile(tiff_path) as tif:
                ome_xml = getattr(tif, "ome_metadata", None)
                if ome_xml:
                    match = re.search(
                        r'PhysicalSizeX\s*=\s*["\']([0-9.]+)["\']', str(ome_xml)
                    )
                    if match and float(match.group(1)) > 0:
                        return float(match.group(1)), True

                if len(tif.pages) > 0:
                    tags = tif.pages[0].tags
                    desc_tag = tags.get("ImageDescription") or tags.get(270)
                    if desc_tag is not None:
                        match = re.search(
                            r'PhysicalSizeX\s*=\s*["\']([0-9.]+)["\']', str(desc_tag.value)
                        )
                        if match and float(match.group(1)) > 0:
                            return float(match.group(1)), True

                    xres_tag = tags.get("XResolution") or tags.get(282)
                    unit_tag = tags.get("ResolutionUnit") or tags.get(296)
                    if xres_tag is not None and unit_tag is not None:
                        x_res = _parse_rational(xres_tag.value)
                        um_factor = _unit_to_um_factor(unit_tag.value)
                        if x_res > 0 and um_factor > 0:
                            return um_factor / x_res, True
        except Exception:
            pass

    # 2. Check via OpenSlide (both openslide.mpp-x and tiff.XResolution / tiff.ResolutionUnit)
    if HAS_OPENSLIDE:
        try:
            s = openslide.OpenSlide(tiff_path)
            props = dict(s.properties)
            s.close()
            mpp = props.get(openslide.PROPERTY_NAME_MPP_X) or props.get("openslide.mpp-x")
            if mpp is not None and float(mpp) > 0:
                return float(mpp), True
            x_res = _parse_rational(props.get("tiff.XResolution"))
            um_factor = _unit_to_um_factor(props.get("tiff.ResolutionUnit"))
            if x_res > 0 and um_factor > 0:
                return um_factor / x_res, True
        except Exception:
            pass

    # 3. Check via PIL (tag_v2, tag, and info['dpi'])
    try:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(tiff_path) as img:
            for meta in (getattr(img, "tag_v2", None), getattr(img, "tag", None)):
                if not meta:
                    continue
                if 270 in meta:
                    match = re.search(r'PhysicalSizeX\s*=\s*["\']([0-9.]+)["\']', str(meta[270]))
                    if match and float(match.group(1)) > 0:
                        return float(match.group(1)), True
                if 282 in meta and 296 in meta:
                    x_res = _parse_rational(meta[282])
                    um_factor = _unit_to_um_factor(meta[296])
                    if x_res > 0 and um_factor > 0:
                        return um_factor / x_res, True
            info = getattr(img, "info", {}) or {}
            if "dpi" in info and isinstance(info["dpi"], (list, tuple)) and len(info["dpi"]) >= 1:
                x_dpi = float(info["dpi"][0])
                if x_dpi > 0:
                    return 25400.0 / x_dpi, True
    except Exception:
        pass

    # 4. Direct binary TIFF / BigTIFF IFD header parser (works on any Python/Pillow version)
    try:
        with open(tiff_path, "rb") as f:
            hdr = f.read(16)
            bo = "<" if hdr[:2] == b"II" else (">" if hdr[:2] == b"MM" else None)
            if bo:
                ver = struct.unpack(bo + "H", hdr[2:4])[0]
                if ver == 42:  # Standard TIFF
                    ifd_off = struct.unpack(bo + "I", hdr[4:8])[0]
                    f.seek(ifd_off)
                    n_entries = struct.unpack(bo + "H", f.read(2))[0]
                    x_res, unit = 0.0, 2
                    for _ in range(n_entries):
                        tag, typ, cnt, val_bytes = struct.unpack(bo + "HHII", f.read(12))
                        if tag == 282 and typ == 5:
                            cur = f.tell()
                            f.seek(val_bytes)
                            num, den = struct.unpack(bo + "II", f.read(8))
                            if den:
                                x_res = float(num) / float(den)
                            f.seek(cur)
                        elif tag == 296:
                            unit = struct.unpack(bo + "H", struct.pack(bo + "I", val_bytes)[:2])[0]
                    um_factor = _unit_to_um_factor(unit)
                    if x_res > 0 and um_factor > 0:
                        return um_factor / x_res, True
                elif ver == 43:  # BigTIFF
                    ifd_off = struct.unpack(bo + "Q", hdr[8:16])[0]
                    f.seek(ifd_off)
                    n_entries = struct.unpack(bo + "Q", f.read(8))[0]
                    x_res, unit = 0.0, 2
                    for _ in range(n_entries):
                        tag, typ, cnt, val_off = struct.unpack(bo + "HHQQ", f.read(20))
                        if tag == 282 and typ == 5:
                            num, den = struct.unpack(bo + "II", struct.pack(bo + "Q", val_off))
                            if den:
                                x_res = float(num) / float(den)
                        elif tag == 296:
                            unit = int(val_off & 0xFFFF)
                    um_factor = _unit_to_um_factor(unit)
                    if x_res > 0 and um_factor > 0:
                        return um_factor / x_res, True
    except Exception:
        pass

    raise ValueError(f"Could not extract Micron-Per-Pixel (MPP) metadata from WSI: {tiff_path}")


def count_wsi_specimens_and_cores(thumb_rgb: np.ndarray) -> Tuple[int, int]:
    """
    Automatically count the number of distinct tissue specimens (serial section clusters)
    and individual biopsy cores from a WSI overview RGB image.

    Returns
    -------
    (num_specimens, num_cores) : Tuple[int, int]
        - num_specimens : Number of separated specimen groups/sections on the slide
                          (e.g., 2 when two serial section passes of the cores are mounted on one slide,
                          or 1 when a single pass of cores is present).
        - num_cores     : Total number of distinct tissue core pieces detected on the slide.
    """
    from scipy import ndimage

    if thumb_rgb is None or thumb_rgb.size == 0:
        return 1, 1

    # Resize to a consistent ~1024px analysis grid so morphological kernels scale uniformly
    h, w = thumb_rgb.shape[:2]
    if max(h, w) > 1024:
        sc = 1024.0 / float(max(h, w))
        arr = cv2.resize(
            thumb_rgb,
            (max(1, int(round(w * sc))), max(1, int(round(h * sc)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        arr = thumb_rgb

    # H&E stained tissue has pink/purple chromatic saturation (sat > 15) and absorbs green (G < 220),
    # whereas un-scanned background (~204 grey) and blank slide glass (~235-255 white) have sat <= 10.
    g_ch = arr[:, :, 1].astype(np.int16)
    sat = np.max(arr, axis=2).astype(np.int16) - np.min(arr, axis=2).astype(np.int16)
    tissue = (sat > 15) & (g_ch < 220)

    if not np.any(tissue):
        return 1, 1

    # 1. Individual tissue cores (close minor internal tears, fill holes)
    core_mask = ndimage.binary_closing(tissue, structure=np.ones((7, 7)))
    core_mask = ndimage.binary_fill_holes(core_mask)
    lbl_cores, n_cores_raw = ndimage.label(core_mask)
    if n_cores_raw == 0:
        return 1, 1

    core_sizes = ndimage.sum(core_mask, lbl_cores, range(1, n_cores_raw + 1))
    tot_tissue = float(np.sum(core_sizes)) if len(core_sizes) > 0 else 1.0
    min_core_px = max(300.0, tot_tissue * 0.03)
    valid_core_indices = [
        idx for idx, sz in enumerate(core_sizes, start=1) if float(sz) >= min_core_px
    ]
    num_cores = max(1, len(valid_core_indices))

    # 2. Specimen clusters (group adjacent cores belonging to the same biopsy section mount)
    k_clust = max(15, int(round(max(arr.shape[:2]) * 0.044)))
    cluster_mask = ndimage.binary_dilation(core_mask, structure=np.ones((k_clust, k_clust)))
    lbl_spec, _ = ndimage.label(cluster_mask)

    valid_spec_labels = set()
    for idx_c in valid_core_indices:
        pts = np.argwhere(lbl_cores == idx_c)
        if len(pts) > 0:
            valid_spec_labels.add(int(lbl_spec[pts[0][0], pts[0][1]]))

    num_specimens = max(1, len(valid_spec_labels))
    return num_specimens, num_cores

