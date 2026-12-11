"""
core/config.py
==============
Centralised constants, theme palette, and default parameters for the
Glomerular Morphometry & Nuclear Profiling pipeline.

Every other module imports from here — nothing else defines magic numbers.
"""

import os

# ---------------------------------------------------------------------------
#  Path Helpers
# ---------------------------------------------------------------------------

# TOOL/ directory (parent of core/)
TOOL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Default model paths (relative to TOOL/)
DEFAULT_SEGFORMER_WEIGHTS = os.path.join(TOOL_DIR, "best_segformer.pth")
DEFAULT_STARDIST_FALLBACK_NAME = "stardist_he_60_20_20"
DEFAULT_STARDIST_MODEL_NAME = (
    "stardist_he_finetuned"
    if os.path.isdir(os.path.join(TOOL_DIR, "stardist_he_finetuned"))
    else "stardist_he_60_20_20"
)
DEFAULT_STARDIST_BASEDIR = TOOL_DIR

# ---------------------------------------------------------------------------
#  CellViT (nuclei segmentation — replaces StarDist in the app)
# ---------------------------------------------------------------------------

# Fine-tuned weights (state_dict saved by fine_tune_cellvit_sam.py)
DEFAULT_CELLVIT_WEIGHTS = os.path.join(TOOL_DIR, "cellvit_sam_binary_best.pth")

# The .pth only holds numbers; the CellViTSAM *class* lives in the CellViT
# GitHub repo (https://github.com/TIO-IKIM/CellViT). We look for it in this
# order — the first folder that exists is used:
#   1. $CELLVIT_PATH environment variable
#   2. TOOL/CellViT (Local inside the tool)
#   3. TOOL/third_party/CellViT
#   4. ../CellViT   (the location run_cellvit_inference_sam.py expects)
CELLVIT_REPO_CANDIDATES = [
    os.environ.get("CELLVIT_PATH", ""),
    os.path.join(TOOL_DIR, "CellViT"),
    os.path.join(TOOL_DIR, "third_party", "CellViT"),
    os.path.abspath(os.path.join(TOOL_DIR, "..", "CellViT")),
]

CELLVIT_VIT_STRUCTURE = "SAM-H"    # must match how the .pth was trained
CELLVIT_NUM_NUCLEI_CLASSES = 2     # binary: background / nucleus
CELLVIT_NUM_TISSUE_CLASSES = 0

# Upscale crops before CellViT (1.0 = native slide resolution).
# Set this to whatever scale your fine-tuning PNGs were at.
CELLVIT_ZOOM_FACTOR = 1.0

# Large crops are split into tiles so GPU memory stays bounded.
# Must be a multiple of 16 and <= 1024 (SAM positional-embedding limit).
CELLVIT_TILE_SIZE = 512
CELLVIT_TILE_OVERLAP = 64

# Post-processing (same values as run_cellvit_inference_sam.py)
CELLVIT_MIN_OBJECT_SIZE = 64       # px — smaller blobs are noise
CELLVIT_PEAK_MIN_DISTANCE = 10     # px — min distance between two nuclei centres
CELLVIT_DISTANCE_SIGMA = 2.0       # Gaussian smoothing of the distance map

# ---------------------------------------------------------------------------
#  WSI Mask Overlay (Tab 1 preview)
# ---------------------------------------------------------------------------

OVERLAY_DEFAULT_ALPHA = 0.40               # 0 = invisible, 1 = solid colour
OVERLAY_FILL_RGB = (62, 207, 142)          # theme accent green
OVERLAY_CONTOUR_RGB = (255, 255, 0)        # yellow outline
OVERLAY_MAX_PREVIEW_PX = 1600              # longest side of the preview image

# ---------------------------------------------------------------------------
#  UI Theme (Supabase Dark Palette)
# ---------------------------------------------------------------------------

THEME = {
    "bg": "#121212",
    "surface": "#1c1c1c",
    "border": "#2e2e2e",
    "text": "#ededed",
    "text_muted": "#888888",
    "accent": "#3ecf8e",
    "accent_dim": "#2a8f62",
    "error": "#f04438",
    "warn": "#f5a623",
}

# ---------------------------------------------------------------------------
#  Slide & Mask Defaults
# ---------------------------------------------------------------------------

WSI_PATTERNS = ("*.ome.tif", "*.ome.tiff", "*.tif", "*.tiff")
DEFAULT_MIN_AREA_PX = 500     # min connected-component area (post-extraction)
DEFAULT_ZOOM_FACTOR = 1.0     # StarDist inference zoom (1.0 = normal resolution)

# ---------------------------------------------------------------------------
#  SegFormer Inference Defaults
# ---------------------------------------------------------------------------

SEGFORMER_PATCH_SIZE = 512
SEGFORMER_STRIDE = 256
SEGFORMER_SCALE_FACTOR = 4
SEGFORMER_PROB_THRESHOLD = 0.45
SEGFORMER_GAUSSIAN_SIGMA = 0.40
SEGFORMER_MIN_AREA_PX = 30_000
SEGFORMER_MAX_AREA_PX = 3_300_000
SEGFORMER_MIN_CIRCULARITY = 0.0
SEGFORMER_MIN_SOLIDITY = 0.35
SEGFORMER_MIN_ASPECT_RATIO = 0.40
SEGFORMER_MIN_CONFIDENCE = 0.55
SEGFORMER_CROP_PADDING = 64

# ImageNet normalisation constants
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
