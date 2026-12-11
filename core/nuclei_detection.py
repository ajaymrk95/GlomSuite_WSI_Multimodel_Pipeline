"""
core/nuclei_detection.py
========================
Stage 3 — StarDist nuclear inference on each glomerulus crop.

Auto-discovers the ``stardist_he_60_20_20`` model folder and runs:
  1. cv2.resize with zoom_factor (2.5×)
  2. csbdeep normalize(1, 99.8)
  3. model.predict_instances
  4. Scale centroids back, filter inside mask
  5. Compute cellularity density (nuclei / 1000 µm²)
"""

import json
import os
import shutil
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import psutil
except ImportError:
    psutil = None

# --- FORCE TENSORFLOW TO CPU ---
# PyTorch will still use the GPU for the heavy WSI segmentation (SegFormer),
# but TensorFlow/StarDist will use the CPU to avoid cuDNN version conflicts.
# StarDist on small crops is very fast on CPU.
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
# -------------------------------

from .config import (
    DEFAULT_STARDIST_BASEDIR,
    DEFAULT_STARDIST_FALLBACK_NAME,
    DEFAULT_STARDIST_MODEL_NAME,
    DEFAULT_ZOOM_FACTOR,
)
from .data_models import GlomerulusData
from .visualization import make_3panel_figure_bytes


# ---------------------------------------------------------------------------
#  Model Discovery & Loading
# ---------------------------------------------------------------------------

def _find_stardist_model(basedir: str = DEFAULT_STARDIST_BASEDIR,
                         model_name: str = DEFAULT_STARDIST_MODEL_NAME,
                         ) -> Tuple[str, str]:
    """
    Locate the StarDist model folder.  Returns (model_name, basedir).
    Checks `model_name` (default `stardist_he_finetuned`) first, then falls
    back to `stardist_he_60_20_20` or any loose `.h5` weights file.
    """
    for candidate_name in (model_name, DEFAULT_STARDIST_FALLBACK_NAME):
        model_dir = os.path.join(basedir, candidate_name)
        if os.path.isdir(model_dir):
            weights = os.path.join(model_dir, "weights_best.h5")
            config = os.path.join(model_dir, "config.json")
            if os.path.isfile(weights) and os.path.isfile(config):
                return candidate_name, basedir

    # Fallback: look for loose .h5 in basedir and bootstrap a folder
    for fname in sorted(os.listdir(basedir)):
        if fname.endswith(".h5") and "stardist" in fname.lower():
            return ensure_model_folder_ready(os.path.join(basedir, fname))

    raise FileNotFoundError(
        f"StarDist model '{model_name}' not found in {basedir}. "
        "Place the model folder or a .h5 weights file there."
    )


def ensure_model_folder_ready(weights_file: str) -> Tuple[str, str]:
    """
    Ensure a valid StarDist model folder exists for a loose weights file.
    Creates config.json and thresholds.json if they are missing.
    """
    folder_dir = os.path.dirname(os.path.abspath(weights_file))
    model_name = DEFAULT_STARDIST_MODEL_NAME

    candidate = os.path.join(folder_dir, model_name)
    if (
        os.path.isdir(candidate)
        and os.path.isfile(os.path.join(candidate, "weights_best.h5"))
    ):
        return model_name, folder_dir

    os.makedirs(candidate, exist_ok=True)
    target_weights = os.path.join(candidate, "weights_best.h5")
    if not os.path.isfile(target_weights):
        shutil.copy2(weights_file, target_weights)

    config_path = os.path.join(candidate, "config.json")
    if not os.path.isfile(config_path):
        config = {
            "n_dim": 2,
            "axes": "YXC",
            "n_channel_in": 3,
            "n_channel_out": 33,
            "train_checkpoint": "weights_best.h5",
            "train_checkpoint_last": "weights_last.h5",
            "train_checkpoint_epoch": "weights_now.h5",
            "n_rays": 32,
            "grid": [2, 2],
            "backbone": "unet",
            "unet_n_depth": 3,
            "unet_kernel_size": [3, 3],
            "unet_n_filter_base": 32,
            "unet_n_conv_per_depth": 2,
            "unet_pool": [2, 2],
            "unet_activation": "relu",
            "unet_last_activation": "relu",
            "unet_batch_norm": False,
            "unet_dropout": 0.0,
            "unet_prefix": "",
            "net_conv_after_unet": 128,
            "use_gpu": False,
        }
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)

    thresh_path = os.path.join(candidate, "thresholds.json")
    if not os.path.isfile(thresh_path):
        thresholds = {"prob": 0.553228, "nms": 0.3}
        with open(thresh_path, "w") as f:
            json.dump(thresholds, f, indent=2)

    return model_name, folder_dir


def load_stardist_model(model_name: str, basedir: str):
    """Load StarDist2D from a model folder."""
    from stardist.models import StarDist2D

    return StarDist2D(None, name=model_name, basedir=basedir)


# ---------------------------------------------------------------------------
#  Nuclear Profiling
# ---------------------------------------------------------------------------

def run_stardist_profiling(
    glomeruli: List[GlomerulusData],
    basedir: str = DEFAULT_STARDIST_BASEDIR,
    model_name: str = DEFAULT_STARDIST_MODEL_NAME,
    zoom_factor: float = DEFAULT_ZOOM_FACTOR,
    progress_cb: Optional[Callable] = None,
) -> Dict[str, object]:
    """
    Run StarDist on every glomerulus crop **in-place**.

    Populates each ``GlomerulusData`` with:
      nuclei_count, cellularity_density, valid_nuc_x/y, panel_fig_bytes,
      nuclei_labels, nuclei_model, nuclei_time_s

    Returns performance and resource statistics dict.
    """
    from csbdeep.utils import normalize

    t0 = time.perf_counter()
    name, bdir = _find_stardist_model(basedir, model_name)
    model = load_stardist_model(name, bdir)
    load_time = time.perf_counter() - t0

    proc = psutil.Process() if psutil else None
    mem_before = proc.memory_info().rss / (1024 * 1024) if proc else 0.0

    total = len(glomeruli)
    t_start = time.perf_counter()

    for idx, g in enumerate(glomeruli):
        if progress_cb:
            progress_cb(idx + 1, total, g.gid)

        t_glom = time.perf_counter()
        crop_img = g.crop_rgb
        crop_mask = g.crop_mask
        h, w = crop_img.shape[:2]

        # 1. Zoom
        if zoom_factor != 1.0:
            zoomed = cv2.resize(
                crop_img, None,
                fx=zoom_factor, fy=zoom_factor,
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            zoomed = crop_img

        # 2. Normalise
        img_norm = normalize(zoomed, 1, 99.8, axis=(0, 1))

        # 3. Predict
        labels_raw, details = model.predict_instances(img_norm, show_tile_progress=False)

        # Rescale label mask back if zoomed
        if zoom_factor != 1.0:
            labels_full = cv2.resize(
                labels_raw.astype(np.float32), (w, h),
                interpolation=cv2.INTER_NEAREST,
            ).astype(np.int32)
        else:
            labels_full = labels_raw.astype(np.int32)

        # 4. Scale centroids back
        centroids = details["points"] / zoom_factor

        # 5. Filter inside mask
        valid_x: List[int] = []
        valid_y: List[int] = []
        mask_h, mask_w = crop_mask.shape[:2]
        keep_ids = [0]

        for inst_id, pt in enumerate(centroids, start=1):
            py, px = int(round(pt[0])), int(round(pt[1]))
            if 0 <= py < mask_h and 0 <= px < mask_w:
                if crop_mask[py, px] == 1:
                    valid_x.append(px)
                    valid_y.append(py)
                    keep_ids.append(inst_id)

        # Filter label mask to keep only retained nuclei
        if labels_full.max() > 0:
            lut = np.zeros(int(labels_full.max()) + 1, dtype=np.int32)
            for new_id, old_id in enumerate(keep_ids[1:], start=1):
                if old_id < len(lut):
                    lut[old_id] = new_id
            kept_labels = lut[labels_full]
        else:
            kept_labels = labels_full

        nuclei_count = len(valid_x)

        # 6. Density (safely ensure area_um2 is populated)
        area_val = float(getattr(g, "area_um2", getattr(g, "area", 0.0)) or 0.0)
        if area_val <= 0.0 and crop_mask is not None:
            area_val = float(np.sum(crop_mask > 0)) * (0.65 ** 2)
        g.area_um2 = area_val
        density = (nuclei_count / area_val) * 1000.0 if area_val > 0 else 0.0

        g.nuclei_count = nuclei_count
        g.cellularity_density = density
        g.valid_nuc_x = valid_x
        g.valid_nuc_y = valid_y
        g.nuclei_labels = kept_labels.astype(np.uint16 if nuclei_count < 65535 else np.int32)
        g.nuclei_model = f"StarDist ({name})"
        g.nuclei_time_s = time.perf_counter() - t_glom

        # 7. Render 3-panel figure
        g.panel_fig_bytes = make_3panel_figure_bytes(g)

        # Store in model_results dictionary for permanent multi-model side-by-side display
        if not hasattr(g, "model_results") or g.model_results is None:
            g.model_results = {}
        g.model_results["StarDist"] = {
            "model_name": f"StarDist ({name})",
            "nuclei_count": nuclei_count,
            "cellularity_density": density,
            "valid_nuc_x": valid_x,
            "valid_nuc_y": valid_y,
            "nuclei_time_s": g.nuclei_time_s,
            "panel_fig_bytes": g.panel_fig_bytes,
        }

    total_time = time.perf_counter() - t_start
    mem_after = proc.memory_info().rss / (1024 * 1024) if proc else 0.0
    mem_delta = max(0.0, mem_after - mem_before)

    return {
        "model": f"StarDist ({name})",
        "device": "CPU (tf-isolated)",
        "load_time_s": load_time,
        "inference_time_s": total_time,
        "glomeruli": total,
        "ram_mb": mem_after,
        "ram_delta_mb": mem_delta,
        "vram_mb": 0.0,
    }
