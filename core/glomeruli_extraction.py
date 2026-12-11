"""
core/glomeruli_extraction.py
============================
Stage 2 — convert the SegFormer binary mask + WSI into a list of
GlomerulusData objects ready for nuclei profiling (CellViT).

Uses connected-components analysis on the mask, filters by area,
and extracts RGB crops with their per-component masks.
"""

from typing import List

import cv2
import numpy as np

from .config import DEFAULT_MIN_AREA_PX
from .data_models import GlomerulusData, SlideContainer


def build_slide_container(
    slide_rgb: np.ndarray,
    mask: np.ndarray,
    mpp: float,
    slide_path: str,
) -> SlideContainer:
    """Wrap loaded arrays into a SlideContainer."""
    h, w = slide_rgb.shape[:2]
    return SlideContainer(
        slide=slide_rgb,
        mask=mask,
        height=h,
        width=w,
        mpp=mpp,
        slide_path=slide_path,
    )


def extract_glomeruli_from_crops(
    glom_crops: list,
    mpp: float,
    min_area_px: int = DEFAULT_MIN_AREA_PX,
) -> List[GlomerulusData]:
    """
    Convert the raw crop dicts produced by ``segmentation.run_segformer_inference``
    into ``GlomerulusData`` objects.

    Each crop dict has keys:
      crop_rgb, crop_mask, x, y, w, h, area_full, circularity, confidence

    Parameters
    ----------
    glom_crops : list[dict]
        Output from ``run_segformer_inference``.
    mpp : float
        Micron-per-pixel for area conversion.
    min_area_px : int
        Minimum foreground pixel count to keep.

    Returns
    -------
    List[GlomerulusData]
    """
    glomeruli: List[GlomerulusData] = []
    gid = 1

    for crop_info in glom_crops:
        crop_rgb = crop_info["crop_rgb"]
        crop_mask = crop_info["crop_mask"]

        # Normalise mask to 0/1 for nuclei point-in-mask checks
        mask_01 = (crop_mask > 127).astype(np.uint8)
        pixel_count = int(np.sum(mask_01))

        if pixel_count < min_area_px:
            continue

        area_um2 = float(pixel_count) * (mpp ** 2)

        # Ensure uint8 RGB
        if crop_rgb.dtype != np.uint8:
            crop_rgb = cv2.normalize(
                crop_rgb, None, 0, 255, cv2.NORM_MINMAX
            ).astype(np.uint8)

        g = GlomerulusData(
            gid=gid,
            x=crop_info["x"],
            y=crop_info["y"],
            w=crop_info["w"],
            h=crop_info["h"],
            pixel_count=pixel_count,
            area_um2=area_um2,
            crop_rgb=crop_rgb,
            crop_mask=mask_01,
        )
        glomeruli.append(g)
        gid += 1

    return glomeruli
