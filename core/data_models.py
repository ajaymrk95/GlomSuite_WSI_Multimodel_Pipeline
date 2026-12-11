"""
core/data_models.py
===================
Dataclasses used across the pipeline.

  - GlomerulusData : per-glomerulus metrics, crops, and nuclei coordinates
  - SlideContainer : loaded WSI + mask + resolution metadata
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class GlomerulusData:
    """Stores metrics and image crops for a single glomerulus."""

    gid: int                                    # 1-based glomerulus ID
    x: int = 0                                  # bounding-box origin X (pixels, full-res)
    y: int = 0                                  # bounding-box origin Y
    w: int = 0                                  # bounding-box width
    h: int = 0                                  # bounding-box height
    pixel_count: int = 0                        # foreground pixel count inside mask
    area_um2: float = 0.0                       # area in µm² (pixel_count × mpp²)
    crop_rgb: Optional[np.ndarray] = None       # (H, W, 3) uint8 RGB crop
    crop_mask: Optional[np.ndarray] = None      # (H, W)    uint8 binary mask crop (0/1 or 0/255)

    # Populated after nuclei inference (active / last run model)
    nuclei_count: int = 0
    cellularity_density: float = 0.0            # nuclei per 1000 µm²
    valid_nuc_x: List[int] = field(default_factory=list)
    valid_nuc_y: List[int] = field(default_factory=list)
    panel_fig_bytes: Optional[bytes] = None

    # Instance mask of kept nuclei, same size as crop_rgb
    # (0 = background, 1..N = nucleus id). None if the model doesn't provide it.
    nuclei_labels: Optional[np.ndarray] = None
    nuclei_model: str = ""                      # e.g. "CellViT" or "StarDist"
    nuclei_time_s: float = 0.0                  # inference time for this glomerulus

    # Multi-model audit storage: preserves predictions and 3-panel figures for BOTH models
    model_results: Dict[str, dict] = field(default_factory=dict)

    def __post_init__(self):
        self.gid = int(self.gid)
        self.x = int(self.x)
        self.y = int(self.y)
        self.w = int(self.w)
        self.h = int(self.h)

        if (self.pixel_count is None or self.pixel_count <= 0) and self.crop_mask is not None:
            self.pixel_count = int(np.sum(self.crop_mask > 0))
        else:
            self.pixel_count = int(self.pixel_count or 0)

        if self.area_um2 is None or float(self.area_um2) <= 0.0:
            # Fallback using default 0.65 µm/px if area_um2 was not provided
            self.area_um2 = float(self.pixel_count) * (0.65 ** 2)
        else:
            self.area_um2 = float(self.area_um2)

        if self.model_results is None:
            self.model_results = {}

    # Backward-compatible aliases so `.area`, `.area_px`, and `.area_full` never fail
    @property
    def area(self) -> float:
        return float(self.area_um2)

    @area.setter
    def area(self, value: float) -> None:
        self.area_um2 = float(value)

    @property
    def area_px(self) -> int:
        return int(self.pixel_count)

    @property
    def area_full(self) -> int:
        return int(self.pixel_count)


@dataclass
class SlideContainer:
    """Holds the loaded slide array, mask, and resolution metadata."""

    slide: np.ndarray           # (H, W, 3) uint8 RGB
    mask: np.ndarray            # (H, W)    uint8 binary (0/255)
    height: int
    width: int
    mpp: float                  # micron-per-pixel
    slide_path: str
