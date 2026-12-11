"""
core/segmentation.py
====================
SegFormer-B0 WSI inference with Gaussian-weighted patch stitching.

This is the direct refactor of  extract_wsi_glomeruli_segformer_gaussian_fast.py
into a callable function that returns numpy arrays instead of writing files,
and accepts a progress callback for Streamlit integration.
"""
from __future__ import annotations

import os
from typing import Callable, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .config import (
    DEFAULT_SEGFORMER_WEIGHTS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SEGFORMER_CROP_PADDING,
    SEGFORMER_GAUSSIAN_SIGMA,
    SEGFORMER_MAX_AREA_PX,
    SEGFORMER_MIN_AREA_PX,
    SEGFORMER_MIN_ASPECT_RATIO,
    SEGFORMER_MIN_CIRCULARITY,
    SEGFORMER_MIN_CONFIDENCE,
    SEGFORMER_MIN_SOLIDITY,
    SEGFORMER_PATCH_SIZE,
    SEGFORMER_PROB_THRESHOLD,
    SEGFORMER_SCALE_FACTOR,
    SEGFORMER_STRIDE,
)
from .file_io import (
    get_wsi_dimensions,
    open_wsi,
    read_wsi_patch,
    read_wsi_patch_safe,
)


# ---------------------------------------------------------------------------
#  Gaussian Weight Map
# ---------------------------------------------------------------------------

def create_gaussian_weight_map(size: int, sigma: float = 0.40) -> np.ndarray:
    """2-D Gaussian bell centred on the patch — suppresses tile-edge artefacts."""
    axis = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    d = np.sqrt(xx * xx + yy * yy)
    g = np.exp(-(d ** 2) / (2.0 * sigma ** 2))
    return g.astype(np.float32)


# ---------------------------------------------------------------------------
#  Model Loader
# ---------------------------------------------------------------------------

def _remap_hf_segformer_state_dict(state_dict: dict, target_state_dict: dict) -> dict:
    """
    Remap legacy HuggingFace SegFormer state_dict keys (transformers 4.x) to
    transformers 5.x key names if needed, or return as-is if already matching.
    """
    if not any(k.startswith("segformer.encoder.") for k in state_dict) or any(
        k.startswith("segformer.encoder.") for k in target_state_dict
    ):
        return state_dict

    import re
    remapped = {}
    for k, v in state_dict.items():
        new_k = k
        # 1. Patch embeddings: segformer.encoder.patch_embeddings.{i}.* -> segformer.stages.{i}.patch_embeddings.*
        new_k = re.sub(
            r"^segformer\.encoder\.patch_embeddings\.(\d+)\.",
            r"segformer.stages.\1.patch_embeddings.",
            new_k,
        )
        # 2. Encoder layer norms: segformer.encoder.layer_norm.{i}.* -> segformer.stages.{i}.layer_norm.*
        new_k = re.sub(
            r"^segformer\.encoder\.layer_norm\.(\d+)\.",
            r"segformer.stages.\1.layer_norm.",
            new_k,
        )
        # 3. Encoder blocks: segformer.encoder.block.{i}.{j}.* -> segformer.stages.{i}.blocks.{j}.*
        new_k = re.sub(
            r"^segformer\.encoder\.block\.(\d+)\.(\d+)\.",
            r"segformer.stages.\1.blocks.\2.",
            new_k,
        )
        # Inside blocks:
        new_k = new_k.replace(".layer_norm_1.", ".layernorm_before.")
        new_k = new_k.replace(".layer_norm_2.", ".layernorm_after.")
        new_k = new_k.replace(".attention.self.query.", ".attention.q_proj.")
        new_k = new_k.replace(".attention.self.key.", ".attention.k_proj.")
        new_k = new_k.replace(".attention.self.value.", ".attention.v_proj.")
        new_k = new_k.replace(".attention.output.dense.", ".attention.o_proj.")
        new_k = new_k.replace(".attention.self.sr.", ".attention.sequence_reduction.sequence_reduction.")
        new_k = new_k.replace(".attention.self.layer_norm.", ".attention.sequence_reduction.layer_norm.")
        new_k = new_k.replace(".mlp.dense1.", ".mlp.fc1.")
        new_k = new_k.replace(".mlp.dense2.", ".mlp.fc2.")
        # 4. Decode head: decode_head.linear_c.{i}.proj.* -> decode_head.linear_projections.{i}.proj.*
        new_k = re.sub(
            r"^decode_head\.linear_c\.(\d+)\.proj\.",
            r"decode_head.linear_projections.\1.proj.",
            new_k,
        )
        remapped[new_k] = v
    return remapped


def load_segformer_model(weights_path: str = DEFAULT_SEGFORMER_WEIGHTS,
                         device: Optional[torch.device] = None):
    """
    Load SegFormer (HuggingFace) or SMP UNet-MiT-B0 checkpoint.

    Auto-detects which format the checkpoint uses via the ``use_hf`` flag
    stored by the training script, and automatically remaps legacy HF 4.x
    checkpoint keys if running on transformers >= 5.0.

    Returns
    -------
    (model, use_hf, device)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(weights_path, map_location=device)
    use_hf = checkpoint.get("use_hf", False) if isinstance(checkpoint, dict) else False

    if use_hf:
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        config = SegformerConfig.from_pretrained(
            "nvidia/mit-b0",
            num_labels=2,
            id2label={0: "background", 1: "glomerulus"},
            label2id={"background": 0, "glomerulus": 1},
        )
        model = SegformerForSemanticSegmentation(config).to(device)
        raw_state = checkpoint["model_state"]
        mapped_state = _remap_hf_segformer_state_dict(raw_state, model.state_dict())
        model.load_state_dict(mapped_state)
    else:
        import segmentation_models_pytorch as smp

        model = smp.Unet(
            encoder_name="mit_b0",
            encoder_weights=None,
            in_channels=3,
            classes=1,
        ).to(device)
        state = checkpoint.get("model_state", checkpoint)
        model.load_state_dict(state)

    model.eval()
    return model, use_hf, device


# ---------------------------------------------------------------------------
#  Phase 1: Tile-wise Inference  →  Stitched Probability Map
# ---------------------------------------------------------------------------

def _run_tiling_inference(
    wsi_obj,
    mode: str,
    wsi_w: int,
    wsi_h: int,
    model,
    use_hf: bool,
    device: torch.device,
    patch_size: int,
    stride: int,
    scale_factor: int,
    gaussian_sigma: float,
    progress_cb: Optional[Callable] = None,
) -> np.ndarray:
    """
    Slide over the WSI, run SegFormer on each tile, accumulate
    Gaussian-weighted probability values into a downscaled map.

    Returns the **averaged** probability map  (sc_h, sc_w)  float32.
    """
    MEAN = np.array(IMAGENET_MEAN, dtype=np.float32)
    STD = np.array(IMAGENET_STD, dtype=np.float32)

    sc_w = (wsi_w + scale_factor - 1) // scale_factor
    sc_h = (wsi_h + scale_factor - 1) // scale_factor
    sc_patch = patch_size // scale_factor

    prob_sum = np.zeros((sc_h, sc_w), dtype=np.float32)
    weight_sum = np.zeros((sc_h, sc_w), dtype=np.float32)

    gauss_full = create_gaussian_weight_map(patch_size, sigma=gaussian_sigma)
    gauss_sc = cv2.resize(
        gauss_full, (sc_patch, sc_patch), interpolation=cv2.INTER_AREA
    ).astype(np.float32)

    pad_margin = patch_size // 2
    xs = list(range(-pad_margin, wsi_w, stride))
    ys = list(range(-pad_margin, wsi_h, stride))
    if not xs or xs[-1] < wsi_w - patch_size:
        xs.append(wsi_w - patch_size)
    if not ys or ys[-1] < wsi_h - patch_size:
        ys.append(wsi_h - patch_size)

    total = len(xs) * len(ys)
    step = 0
    skipped = 0

    with torch.no_grad():
        for y in ys:
            for x in xs:
                step += 1
                if progress_cb and (step % 500 == 0 or step == total):
                    progress_cb(step, total, skipped)

                tile = read_wsi_patch_safe(
                    wsi_obj, mode, x, y, patch_size, wsi_w, wsi_h
                )

                # --- skip blank (glass) tiles ---
                xv1, xv2 = max(0, x), min(wsi_w, x + patch_size)
                yv1, yv2 = max(0, y), min(wsi_h, y + patch_size)
                py1, py2 = yv1 - y, yv2 - y
                px1, px2 = xv1 - x, xv2 - x

                if py2 > py1 and px2 > px1:
                    valid_region = tile[py1:py2, px1:px2]
                    if np.mean(valid_region) > 245 and np.std(valid_region) < 3.0:
                        skipped += 1
                        continue
                else:
                    skipped += 1
                    continue

                # --- normalise & predict ---
                img_norm = (tile.astype(np.float32) / 255.0 - MEAN) / STD
                tensor = (
                    torch.from_numpy(img_norm.transpose(2, 0, 1))
                    .unsqueeze(0)
                    .to(device)
                )

                if use_hf:
                    logits = model(pixel_values=tensor).logits
                    logits_up = F.interpolate(
                        logits,
                        size=(patch_size, patch_size),
                        mode="bilinear",
                        align_corners=False,
                    )
                    probs_patch = torch.softmax(logits_up, dim=1)[0, 1].cpu().numpy()
                else:
                    probs_patch = torch.sigmoid(model(tensor)).squeeze().cpu().numpy()

                probs_small = cv2.resize(
                    probs_patch, (sc_patch, sc_patch), interpolation=cv2.INTER_LINEAR
                )

                # --- accumulate ---
                sx = int(np.round(x / scale_factor))
                sy = int(np.round(y / scale_factor))
                ex = min(sc_w, sx + sc_patch)
                ey = min(sc_h, sy + sc_patch)

                gx0, gx1 = max(0, sx), ex
                gy0, gy1 = max(0, sy), ey
                lx0 = gx0 - sx
                lx1 = lx0 + (gx1 - gx0)
                ly0 = gy0 - sy
                ly1 = ly0 + (gy1 - gy0)

                if gx1 <= gx0 or gy1 <= gy0:
                    continue

                w_slice = gauss_sc[ly0:ly1, lx0:lx1]
                p_slice = probs_small[ly0:ly1, lx0:lx1]

                prob_sum[gy0:gy1, gx0:gx1] += p_slice * w_slice
                weight_sum[gy0:gy1, gx0:gx1] += w_slice

    valid = weight_sum > 0
    prob_avg = np.zeros((sc_h, sc_w), dtype=np.float32)
    prob_avg[valid] = prob_sum[valid] / weight_sum[valid]
    return prob_avg


# ---------------------------------------------------------------------------
#  Phase 2: Probability Map  →  Binary Mask + Per-Glomerulus Crops
# ---------------------------------------------------------------------------

def _postprocess_mask(
    prob_avg: np.ndarray,
    prob_threshold: float,
    scale_factor: int,
    min_area_px: int,
) -> np.ndarray:
    """Threshold, morphological cleanup, and small-blob removal."""
    binary = (prob_avg > prob_threshold).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    min_blob_sc = min_area_px // (scale_factor ** 2)
    clean = np.zeros_like(binary)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_blob_sc:
            clean[labels == i] = 255
    return clean


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------

def run_segformer_inference(
    wsi_path: str,
    weights_path: str = DEFAULT_SEGFORMER_WEIGHTS,
    prob_threshold: float = SEGFORMER_PROB_THRESHOLD,
    patch_size: int = SEGFORMER_PATCH_SIZE,
    stride: int = SEGFORMER_STRIDE,
    scale_factor: int = SEGFORMER_SCALE_FACTOR,
    gaussian_sigma: float = SEGFORMER_GAUSSIAN_SIGMA,
    min_area_px: int = SEGFORMER_MIN_AREA_PX,
    max_area_px: int = SEGFORMER_MAX_AREA_PX,
    min_circularity: float = SEGFORMER_MIN_CIRCULARITY,
    min_solidity: float = SEGFORMER_MIN_SOLIDITY,
    min_aspect_ratio: float = SEGFORMER_MIN_ASPECT_RATIO,
    min_confidence: float = SEGFORMER_MIN_CONFIDENCE,
    crop_padding: int = SEGFORMER_CROP_PADDING,
    progress_cb: Optional[Callable] = None,
) -> Tuple[np.ndarray, np.ndarray, list]:
    """
    End-to-end SegFormer WSI inference.

    Parameters
    ----------
    wsi_path : str
        Path to the whole-slide image.
    weights_path : str
        Path to ``best_segformer.pth``.
    progress_cb : callable, optional
        ``(step, total, skipped) -> None``  for UI progress updates.

    Returns
    -------
    full_res_mask : np.ndarray
        Binary mask upscaled to full WSI resolution (H, W) uint8.
    prob_heatmap : np.ndarray
        Probability heatmap at downscaled resolution (uint8, 0-255).
    glom_crops : list[dict]
        Per-glomerulus metadata dicts with keys:
        ``crop_rgb``, ``crop_mask``, ``x``, ``y``, ``w``, ``h``,
        ``area_full``, ``circularity``, ``confidence``.
    """
    # --- load model ---
    model, use_hf, device = load_segformer_model(weights_path)

    # --- open WSI ---
    wsi_obj, mode = open_wsi(wsi_path)
    wsi_w, wsi_h = get_wsi_dimensions(wsi_obj, mode)

    # --- Phase 1: tiling inference ---
    prob_avg = _run_tiling_inference(
        wsi_obj, mode, wsi_w, wsi_h,
        model, use_hf, device,
        patch_size, stride, scale_factor, gaussian_sigma,
        progress_cb,
    )

    prob_heatmap = (prob_avg * 255).astype(np.uint8)

    # --- Phase 2: post-process to binary mask ---
    binary_mask_sc = _postprocess_mask(
        prob_avg, prob_threshold, scale_factor, min_area_px
    )

    # --- Phase 3: extract per-glomerulus crops ---
    contours, _ = cv2.findContours(
        binary_mask_sc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    glom_crops = []
    for cnt in contours:
        area_sc = cv2.contourArea(cnt)
        area_full = area_sc * (scale_factor ** 2)

        if area_full < min_area_px or area_full > max_area_px:
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter < 1:
            continue

        circularity = (4.0 * np.pi * area_sc) / (perimeter ** 2)
        if min_circularity > 0 and circularity < min_circularity:
            continue

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area_sc / hull_area if hull_area > 0 else 0
        if solidity < min_solidity:
            continue

        bx, by, bw, bh = cv2.boundingRect(cnt)
        aspect_ratio = min(bw, bh) / max(bw, bh) if max(bw, bh) > 0 else 0
        if aspect_ratio < min_aspect_ratio:
            continue

        conf = float(np.mean(prob_avg[by:by + bh, bx:bx + bw]))
        if conf < min_confidence:
            continue

        # Full-res coordinates
        gx = bx * scale_factor
        gy = by * scale_factor
        gw = bw * scale_factor
        gh = bh * scale_factor

        x1 = max(0, gx - crop_padding)
        y1 = max(0, gy - crop_padding)
        x2 = min(wsi_w, gx + gw + crop_padding)
        y2 = min(wsi_h, gy + gh + crop_padding)
        crop_w = x2 - x1
        crop_h = y2 - y1

        try:
            crop_rgb = read_wsi_patch(wsi_obj, mode, x1, y1, crop_w, crop_h)
        except Exception:
            continue

        # Build per-crop binary mask from contour
        cnt_full = cnt * scale_factor
        cnt_local = (cnt_full - np.array([x1, y1])).astype(np.int32)

        glom_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
        cv2.drawContours(glom_mask, [cnt_local], -1, 255, -1)

        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        glom_mask = cv2.morphologyEx(glom_mask, cv2.MORPH_CLOSE, close_k)

        try:
            from scipy.ndimage import binary_fill_holes
            glom_mask = (binary_fill_holes(glom_mask > 0) * 255).astype(np.uint8)
        except Exception:
            pass

        glom_crops.append({
            "crop_rgb": crop_rgb,
            "crop_mask": glom_mask,
            "x": x1,
            "y": y1,
            "w": crop_w,
            "h": crop_h,
            "area_full": area_full,
            "circularity": circularity,
            "confidence": conf,
        })

    # --- Upscale mask to full resolution for downstream use ---
    full_res_mask = cv2.resize(
        binary_mask_sc, (wsi_w, wsi_h), interpolation=cv2.INTER_NEAREST
    )

    return full_res_mask, prob_heatmap, glom_crops
