"""
core/cellvit_detection.py
=========================
Stage 3 — CellViT nuclear segmentation on each glomerulus crop.
(Replaces StarDist in the app. The old StarDist code is still in
 core/nuclei_detection.py if you need it for comparison.)

What happens for every glomerulus crop:
  1. (optional) zoom the crop so nuclei are the size CellViT was trained on
  2. split the crop into overlapping tiles (keeps GPU memory small)
  3. run CellViT on each tile -> "is this pixel a nucleus?" probability
  4. stitch tile probabilities back together (average in the overlaps)
  5. threshold -> binary nucleus mask, clean small specks, fill holes
  6. watershed -> split touching nuclei into separate instances
  7. keep only nuclei whose centre lies inside the glomerulus mask
  8. count them and compute cellularity density

Steps 5-6 are the same post-processing as run_cellvit_inference_sam.py.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:
    import psutil
except ImportError:
    psutil = None
from scipy import ndimage
from scipy.ndimage import binary_fill_holes, gaussian_filter
from skimage.feature import peak_local_max
from skimage.morphology import remove_small_objects
from skimage.segmentation import watershed

from .config import (
    CELLVIT_DISTANCE_SIGMA,
    CELLVIT_MIN_OBJECT_SIZE,
    CELLVIT_NUM_NUCLEI_CLASSES,
    CELLVIT_NUM_TISSUE_CLASSES,
    CELLVIT_PEAK_MIN_DISTANCE,
    CELLVIT_REPO_CANDIDATES,
    CELLVIT_TILE_OVERLAP,
    CELLVIT_TILE_SIZE,
    CELLVIT_VIT_STRUCTURE,
    CELLVIT_ZOOM_FACTOR,
    DEFAULT_CELLVIT_WEIGHTS,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from .data_models import GlomerulusData
from .visualization import make_3panel_figure_bytes

PATCH_MULTIPLE = 16   # ViT patch size: input height/width must be a multiple of this


# ---------------------------------------------------------------------------
#  1. Model loading
# ---------------------------------------------------------------------------

def find_cellvit_repo() -> str:
    """Return the first CellViT repo folder that exists, or raise a clear error."""
    for folder in CELLVIT_REPO_CANDIDATES:
        if not folder:
            continue
        model_file = os.path.join(
            folder, "models", "segmentation", "cell_segmentation", "cellvit.py"
        )
        if os.path.isfile(model_file):
            return folder

    searched = "\n  ".join(f for f in CELLVIT_REPO_CANDIDATES if f)
    raise FileNotFoundError(
        "CellViT source code not found. The .pth file only contains weights; "
        "the model class comes from the CellViT repo.\n"
        "Fix:  git clone https://github.com/TIO-IKIM/CellViT.git third_party/CellViT\n"
        "(or set the CELLVIT_PATH environment variable).\nSearched:\n  " + searched
    )


def _import_cellvit_class():
    """Add the CellViT repo to sys.path and import the CellViTSAM class."""
    repo = find_cellvit_repo()
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from models.segmentation.cell_segmentation.cellvit import CellViTSAM
    return CellViTSAM


def _extract_state_dict(checkpoint) -> dict:
    """
    Training scripts save weights in different ways. Handle the common ones:
      - a raw state_dict
      - {"model_state_dict": ...} / {"model_state": ...} / {"state_dict": ...}
    and strip the "module." prefix that DataParallel adds.
    """
    state = checkpoint
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "model_state", "state_dict"):
            if key in checkpoint:
                state = checkpoint[key]
                break

    cleaned = {}
    for name, tensor in state.items():
        if name.startswith("module."):
            name = name[len("module."):]
        cleaned[name] = tensor
    return cleaned


def load_cellvit_model(weights_path: str = DEFAULT_CELLVIT_WEIGHTS,
                       device: Optional[torch.device] = None):
    """Build an empty CellViTSAM and load the fine-tuned weights into it."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.isfile(weights_path):
        raise FileNotFoundError("CellViT weights not found: {}".format(weights_path))

    CellViTSAM = _import_cellvit_class()
    model = CellViTSAM(
        model_path=None,                         # no SAM backbone download needed
        num_nuclei_classes=CELLVIT_NUM_NUCLEI_CLASSES,
        num_tissue_classes=CELLVIT_NUM_TISSUE_CLASSES,
        vit_structure=CELLVIT_VIT_STRUCTURE,
    )

    checkpoint = torch.load(weights_path, map_location=device)
    model.load_state_dict(_extract_state_dict(checkpoint))
    model = model.to(device)
    model.eval()
    return model, device


# ---------------------------------------------------------------------------
#  2. Inference: crop -> nucleus probability map
# ---------------------------------------------------------------------------

def _tile_starts(length: int, tile: int, step: int) -> List[int]:
    """Start positions so tiles cover [0, length) and the last tile ends at the edge."""
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, step))
    starts.append(length - tile)
    return starts


def _predict_tile(model, tile_rgb: np.ndarray, device: torch.device) -> np.ndarray:
    """
    Run CellViT on one RGB tile. Returns an (h, w) float32 array with the
    probability that each pixel belongs to a nucleus.
    """
    h, w = tile_rgb.shape[:2]
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)

    normalised = (tile_rgb.astype(np.float32) / 255.0 - mean) / std
    tensor = torch.from_numpy(normalised.transpose(2, 0, 1)).unsqueeze(0).to(device)

    # ViT needs H and W to be multiples of 16 -> pad by mirroring the edge
    pad_h = (PATCH_MULTIPLE - h % PATCH_MULTIPLE) % PATCH_MULTIPLE
    pad_w = (PATCH_MULTIPLE - w % PATCH_MULTIPLE) % PATCH_MULTIPLE
    if pad_h > 0 or pad_w > 0:
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")

    with torch.no_grad():
        outputs = model(tensor)
        logits = outputs["nuclei_binary_map"][:, :, :h, :w]   # crop padding off
        probs = torch.softmax(logits, dim=1)[0, 1]            # channel 1 = nucleus

    return probs.cpu().numpy().astype(np.float32)


def predict_nucleus_probability(model, crop_rgb: np.ndarray,
                                device: torch.device,
                                tile_size: int = CELLVIT_TILE_SIZE,
                                overlap: int = CELLVIT_TILE_OVERLAP) -> np.ndarray:
    """
    Tile the crop, predict each tile, and average predictions where tiles overlap.
    Returns an (H, W) float32 probability map for the whole crop.
    """
    h, w = crop_rgb.shape[:2]

    # Small images: tiles only make sense when the reflect pad is valid
    if h < 32 or w < 32:
        crop_rgb = cv2.copyMakeBorder(
            crop_rgb, 0, max(0, 32 - h), 0, max(0, 32 - w), cv2.BORDER_REFLECT
        )

    H, W = crop_rgb.shape[:2]
    prob_sum = np.zeros((H, W), dtype=np.float32)
    count = np.zeros((H, W), dtype=np.float32)
    step = tile_size - overlap

    for y in _tile_starts(H, tile_size, step):
        for x in _tile_starts(W, tile_size, step):
            tile = crop_rgb[y:y + tile_size, x:x + tile_size]
            tile_prob = _predict_tile(model, tile, device)
            th, tw = tile_prob.shape
            prob_sum[y:y + th, x:x + tw] += tile_prob
            count[y:y + th, x:x + tw] += 1.0

    prob = prob_sum / np.maximum(count, 1.0)
    return prob[:h, :w]


# ---------------------------------------------------------------------------
#  3. Post-processing: probability map -> separate nuclei (instance labels)
# ---------------------------------------------------------------------------

def probability_to_instances(prob: np.ndarray,
                             min_size: int = CELLVIT_MIN_OBJECT_SIZE,
                             min_distance: int = CELLVIT_PEAK_MIN_DISTANCE,
                             sigma: float = CELLVIT_DISTANCE_SIGMA) -> np.ndarray:
    """
    Turn a nucleus probability map into an instance label image
    (0 = background, 1..N = one id per nucleus).

    Idea of the watershed step: the distance transform is highest in the
    middle of each nucleus. Each local maximum becomes a "seed", and the
    watershed grows the seeds outward until they meet — which splits nuclei
    that are touching each other.
    """
    binary = prob > 0.5                                      # same as argmax for 2 classes
    binary = remove_small_objects(binary, min_size=min_size)
    binary = binary_fill_holes(binary)
    if not binary.any():
        return np.zeros(prob.shape, dtype=np.int32)

    distance = ndimage.distance_transform_edt(binary)
    distance = gaussian_filter(distance, sigma=sigma)

    peaks = peak_local_max(distance, min_distance=min_distance,
                           labels=binary.astype(np.uint8))
    seeds = np.zeros(distance.shape, dtype=bool)
    if len(peaks) > 0:
        seeds[tuple(peaks.T)] = True
    markers, _ = ndimage.label(seeds)

    labels = watershed(-distance, markers, mask=binary)
    return labels.astype(np.int32)


def keep_nuclei_inside_mask(labels: np.ndarray,
                            glom_mask: np.ndarray) -> Tuple[np.ndarray, List[int], List[int]]:
    """
    Keep only nuclei whose centre falls inside the glomerulus mask.
    Returns (relabelled instance image, centre x list, centre y list).
    """
    kept = np.zeros_like(labels)
    xs: List[int] = []
    ys: List[int] = []

    ids = [i for i in np.unique(labels) if i != 0]
    if not ids:
        return kept, xs, ys

    centres = ndimage.center_of_mass(labels > 0, labels, ids)
    h, w = glom_mask.shape[:2]

    # lookup[old_id] = new_id (0 = dropped). Applying it is one array lookup,
    # much faster than scanning the whole image once per nucleus.
    lookup = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    new_id = 0
    for nucleus_id, (cy, cx) in zip(ids, centres):
        py, px = int(round(cy)), int(round(cx))
        if 0 <= py < h and 0 <= px < w and glom_mask[py, px] == 1:
            new_id += 1
            lookup[nucleus_id] = new_id
            xs.append(px)
            ys.append(py)

    kept = lookup[labels]
    return kept, xs, ys


# ---------------------------------------------------------------------------
#  4. Public API — same shape as run_stardist_profiling
# ---------------------------------------------------------------------------

def run_cellvit_profiling(
    glomeruli: List[GlomerulusData],
    weights_path: str = DEFAULT_CELLVIT_WEIGHTS,
    zoom_factor: float = CELLVIT_ZOOM_FACTOR,
    progress_cb: Optional[Callable] = None,
) -> dict:
    """
    Run CellViT on every glomerulus **in-place**.

    Fills in on each GlomerulusData:
      nuclei_count, cellularity_density, valid_nuc_x/y, nuclei_labels,
      nuclei_model, nuclei_time_s, panel_fig_bytes

    Returns a small dict of run statistics (load time, total time, device)
    that the UI can display.
    """
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    proc = psutil.Process() if psutil else None
    mem_before = proc.memory_info().rss / (1024 * 1024) if proc else 0.0

    t0 = time.perf_counter()
    model, device = load_cellvit_model(weights_path)
    load_time = time.perf_counter() - t0

    total = len(glomeruli)
    t_start = time.perf_counter()

    for idx, g in enumerate(glomeruli):
        if progress_cb:
            progress_cb(idx + 1, total, g.gid)

        t_glom = time.perf_counter()
        crop = g.crop_rgb
        h, w = crop.shape[:2]

        # 1. Zoom (optional) so nuclei match the training scale
        if zoom_factor != 1.0:
            model_input = cv2.resize(crop, None, fx=zoom_factor, fy=zoom_factor,
                                     interpolation=cv2.INTER_CUBIC)
        else:
            model_input = crop

        # 2-4. Tiled CellViT prediction
        prob = predict_nucleus_probability(model, model_input, device)

        # 5-6. Probability -> separate nuclei
        labels = probability_to_instances(prob)

        # Back to the crop's own resolution (nearest keeps ids intact).
        # float32 because cv2.resize doesn't accept int32 in every OpenCV build;
        # ids stay exact up to 16 million.
        if zoom_factor != 1.0:
            labels = cv2.resize(labels.astype(np.float32), (w, h),
                                interpolation=cv2.INTER_NEAREST).astype(np.int32)

        # 7. Keep nuclei inside the glomerulus
        kept, xs, ys = keep_nuclei_inside_mask(labels, g.crop_mask)

        # 8. Count + density (nuclei per 1000 µm²)
        count = len(xs)
        area_val = float(getattr(g, "area_um2", getattr(g, "area", 0.0)) or 0.0)
        if area_val <= 0.0 and g.crop_mask is not None:
            area_val = float(np.sum(g.crop_mask > 0)) * (0.65 ** 2)
        g.area_um2 = area_val
        density = (count / area_val) * 1000.0 if area_val > 0 else 0.0

        g.nuclei_count = count
        g.cellularity_density = density
        g.valid_nuc_x = xs
        g.valid_nuc_y = ys
        # uint16 halves memory; fine unless a crop has >65k nuclei
        g.nuclei_labels = kept.astype(np.uint16 if count < 65535 else np.int32)
        g.nuclei_model = "CellViT"
        if device.type == "cuda":
            torch.cuda.synchronize()
        g.nuclei_time_s = time.perf_counter() - t_glom

        g.panel_fig_bytes = make_3panel_figure_bytes(g)

        # Store in model_results dictionary for permanent multi-model side-by-side display
        if not hasattr(g, "model_results") or g.model_results is None:
            g.model_results = {}
        g.model_results["CellViT"] = {
            "model_name": "CellViT",
            "nuclei_count": count,
            "cellularity_density": density,
            "valid_nuc_x": xs,
            "valid_nuc_y": ys,
            "nuclei_time_s": g.nuclei_time_s,
            "panel_fig_bytes": g.panel_fig_bytes,
        }

    total_time = time.perf_counter() - t_start

    vram_peak_mb = 0.0
    if device.type == "cuda":
        vram_peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    mem_after = proc.memory_info().rss / (1024 * 1024) if proc else 0.0
    mem_delta = max(0.0, mem_after - mem_before)

    # Free GPU memory so SegFormer can run again on the next slide
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": "CellViT ({})".format(CELLVIT_VIT_STRUCTURE),
        "device": str(device),
        "load_time_s": load_time,
        "inference_time_s": total_time,
        "glomeruli": total,
        "ram_mb": mem_after,
        "ram_delta_mb": mem_delta,
        "vram_mb": vram_peak_mb,
    }
