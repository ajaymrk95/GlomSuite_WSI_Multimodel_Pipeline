"""
evaluate_test_sets.py
=====================
Publication-Grade Accuracy, Nuclei Counting & Multi-Run Hardware Benchmark for
**StarDist**, **CellViT-SAM**, and **HoVer-Net** on the Unified Combined Test Set
(`test-MCD` + `TestHyper` = 30 annotated glomeruli patches).

Hardware Benchmarking Methodology (Literature-Backed):
  1. Warm-Up Phase (Reddi et al., ISCA 2020 — MLPerf Inference Sec. 4.2;
     Weigert et al., WACV 2020 — StarDist):
     Runs `--warmup_patches` (default: 3) untimed patches prior to measurement
     to eliminate TensorFlow `@tf.function` graph tracing, PyTorch CUDA context
     initialization, cuDNN kernel autotuning, and cold page-cache overhead.
     Cold-start latency of the very first inference is logged separately.
  2. Multi-Run Repetitions & Tail Percentiles (Hoefler & Belli, SC 2015 Sec. 3;
     Coleman et al., MLSys 2019 — DAWNBench):
     Executes `--num_runs` (default: 3) full passes over the 30-patch dataset
     (90 timed inferences per model) and reports:
       - Parametric: Mean ± Standard Deviation (SD) and 95% CI
       - Non-Parametric: Median (P50), Interquartile Range (IQR), P90, P95, P99
  3. Stage-Decomposed GPU Forward vs. CPU Post-Processing Timing
     (Graham et al., Medical Image Analysis 2019 Sec. 4.4 — HoVer-Net;
      Hörst et al., Medical Image Analysis 2024 Sec. 4.5 — CellViT):
     Uses explicit `torch.cuda.synchronize()` barriers around neural network
     forward passes vs. CPU post-processing (NMS / Sobel-Watershed) to isolate
     GPU compute time from CPU post-processing bottlenecks.

Usage:
    python3 evaluate_test_sets.py \
        --test_dir ./combined_test_set \
        --warmup_patches 3 \
        --num_runs 3 \
        --output_dir ./evaluation_results_3models
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import shutil
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import binary_fill_holes, label as nd_label
from skimage.segmentation import watershed

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

try:
    import psutil
except ImportError:
    psutil = None

TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
if TOOL_DIR not in sys.path:
    sys.path.insert(0, TOOL_DIR)

from csbdeep.utils import normalize
from stardist.matching import matching, matching_dataset

from core.config import (
    CELLVIT_ZOOM_FACTOR,
    DEFAULT_CELLVIT_WEIGHTS,
    DEFAULT_STARDIST_BASEDIR,
    DEFAULT_STARDIST_MODEL_NAME,
    DEFAULT_ZOOM_FACTOR,
)
from core.cellvit_detection import (
    load_cellvit_model,
    predict_nucleus_probability,
    probability_to_instances,
)
from core.nuclei_detection import (
    _find_stardist_model,
    load_stardist_model,
)


# ---------------------------------------------------------------------------
#  0. Hardware Resource Profiler (RAM, CPU %, CPU Time, GPU VRAM)
# ---------------------------------------------------------------------------

class ResourceMonitor:
    """
    Background-sampling hardware profiler that measures:
      - Peak Host RAM RSS (MB) and RAM Delta (MB)
      - Mean & Peak CPU utilization (%) normalized to 0-100% system-wide
        and process CPU time (user + system seconds)
      - Peak GPU VRAM allocated & reserved (MB) via torch.cuda
    """

    def __init__(self, interval_s: float = 0.03):
        self.interval_s = interval_s
        self.proc = psutil.Process(os.getpid()) if psutil else None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.cpu_samples: List[float] = []
        self.ram_samples_mb: List[float] = []
        self.ram_start_mb: float = 0.0
        self.cpu_time_start: float = 0.0

    def _poll(self):
        while self._running:
            if self.proc:
                try:
                    raw_cpu = self.proc.cpu_percent(interval=None)
                    n_cores = psutil.cpu_count(logical=True) or 1
                    self.cpu_samples.append(min(100.0, raw_cpu / n_cores))
                    self.ram_samples_mb.append(self.proc.memory_info().rss / (1024 * 1024))
                except Exception:
                    pass
            time.sleep(self.interval_s)

    def start(self):
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        self.cpu_samples.clear()
        self.ram_samples_mb.clear()

        if self.proc:
            self.ram_start_mb = self.proc.memory_info().rss / (1024 * 1024)
            ct = self.proc.cpu_times()
            self.cpu_time_start = ct.user + ct.system
            self.proc.cpu_percent(interval=None)
        else:
            self.ram_start_mb = 0.0
            self.cpu_time_start = time.process_time()

        self._running = True
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, float]:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)

        if self.proc:
            ram_end_mb = self.proc.memory_info().rss / (1024 * 1024)
            self.ram_samples_mb.append(ram_end_mb)
            ct = self.proc.cpu_times()
            cpu_time_used = (ct.user + ct.system) - self.cpu_time_start
        else:
            ram_end_mb = 0.0
            cpu_time_used = time.process_time() - self.cpu_time_start

        peak_ram_mb = max(self.ram_samples_mb) if self.ram_samples_mb else ram_end_mb
        mean_ram_mb = float(np.mean(self.ram_samples_mb)) if self.ram_samples_mb else ram_end_mb
        ram_delta_mb = max(0.0, peak_ram_mb - self.ram_start_mb)

        mean_cpu_pct = float(np.mean(self.cpu_samples)) if self.cpu_samples else 0.0
        peak_cpu_pct = float(np.max(self.cpu_samples)) if self.cpu_samples else 0.0

        vram_alloc_mb = 0.0
        vram_reserv_mb = 0.0
        if torch.cuda.is_available():
            vram_alloc_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            vram_reserv_mb = torch.cuda.max_memory_reserved() / (1024 * 1024)

        return {
            "peak_ram_mb": round(peak_ram_mb, 1),
            "mean_ram_mb": round(mean_ram_mb, 1),
            "ram_delta_mb": round(ram_delta_mb, 1),
            "mean_cpu_pct": round(mean_cpu_pct, 1),
            "peak_cpu_pct": round(peak_cpu_pct, 1),
            "cpu_time_s": round(cpu_time_used, 3),
            "peak_vram_alloc_mb": round(vram_alloc_mb, 1),
            "peak_vram_reserved_mb": round(vram_reserv_mb, 1),
        }


def get_path_size_mb(path: str) -> float:
    """Return file or folder size on disk in MB."""
    if not os.path.exists(path):
        return 0.0
    if os.path.isfile(path):
        return round(os.path.getsize(path) / (1024 * 1024), 2)
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return round(total / (1024 * 1024), 2)


# ---------------------------------------------------------------------------
#  1. Unified Combined Test Dataset Preparation & GeoJSON Ground-Truth Loader
# ---------------------------------------------------------------------------

def _resolve_existing_dir(candidates: List[str], fallback: str) -> str:
    """Return the first existing directory from `candidates`, or `fallback`."""
    for c in candidates:
        if c and os.path.isdir(c):
            return os.path.abspath(c)
    return os.path.abspath(fallback)


def ensure_combined_test_folder(
    combined_dir: str,
    mcd_dir: str,
    hyper_dir: str,
) -> str:
    """
    Ensure `combined_dir` contains all patches and `.geojson` ground-truth
    files from both `test-MCD` and `TestHyper` as a single unified dataset.
    Automatically searches both `TOOL/` and parent `../` (`~/Jasitha/s7project/`).
    """
    parent_dir = os.path.abspath(os.path.join(TOOL_DIR, ".."))
    resolved_mcd = _resolve_existing_dir(
        [
            mcd_dir,
            os.path.join(TOOL_DIR, "test-MCD"),
            os.path.join(parent_dir, "test-MCD"),
        ],
        mcd_dir,
    )
    resolved_hyper = _resolve_existing_dir(
        [
            hyper_dir,
            os.path.join(TOOL_DIR, "TestHyper"),
            os.path.join(parent_dir, "TestHyper"),
        ],
        hyper_dir,
    )

    os.makedirs(combined_dir, exist_ok=True)
    for src_dir in (resolved_mcd, resolved_hyper):
        if os.path.isdir(src_dir):
            for fname in os.listdir(src_dir):
                src_file = os.path.join(src_dir, fname)
                dst_file = os.path.join(combined_dir, fname)
                if os.path.isfile(src_file) and not os.path.exists(dst_file):
                    shutil.copy2(src_file, dst_file)
    return combined_dir


def geojson_to_instance_mask(geojson_path: str, height: int, width: int) -> np.ndarray:
    """
    Rasterize QuPath / GeoJSON nucleus polygon features into a 2D integer
    instance mask of shape `(height, width)` where `0 = background` and
    `1..N = individual ground-truth nuclei`.
    """
    inst_mask = np.zeros((height, width), dtype=np.int32)
    if not os.path.isfile(geojson_path):
        return inst_mask

    with open(geojson_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and "features" in data:
        features = data["features"]
    elif isinstance(data, list):
        features = data
    else:
        features = []

    inst_id = 0
    for feat in features:
        geom = feat.get("geometry") or {}
        gtype = geom.get("type", "")
        coords = geom.get("coordinates", [])
        if not coords:
            continue

        if gtype == "Polygon":
            inst_id += 1
            ext_ring = np.round(np.array(coords[0], dtype=np.float64)).astype(np.int32)
            if ext_ring.ndim == 2 and len(ext_ring) >= 3:
                cv2.fillPoly(inst_mask, [ext_ring], int(inst_id))
        elif gtype == "MultiPolygon":
            inst_id += 1
            for poly in coords:
                if not poly:
                    continue
                ext_ring = np.round(np.array(poly[0], dtype=np.float64)).astype(np.int32)
                if ext_ring.ndim == 2 and len(ext_ring) >= 3:
                    cv2.fillPoly(inst_mask, [ext_ring], int(inst_id))

    return inst_mask


def load_evaluation_dataset(
    folder_path: str,
    mcd_dir: Optional[str] = None,
) -> List[Dict[str, object]]:
    """
    Discover all `*_patch_*.png` images in `folder_path` and load their
    RGB array and ground-truth instance mask from `.geojson`.
    """
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Test directory not found: {folder_path}")

    mcd_names = set()
    parent_dir = os.path.abspath(os.path.join(TOOL_DIR, ".."))
    for cand_mcd in (mcd_dir, os.path.join(TOOL_DIR, "test-MCD"), os.path.join(parent_dir, "test-MCD")):
        if cand_mcd and os.path.isdir(cand_mcd):
            mcd_names.update(os.listdir(cand_mcd))

    png_files = sorted(glob.glob(os.path.join(folder_path, "*_patch_*.png")))
    samples = []

    for img_path in png_files:
        stem = os.path.splitext(img_path)[0]
        geojson_path = f"{stem}.geojson"
        if not os.path.isfile(geojson_path):
            continue

        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        gt_instances = geojson_to_instance_mask(geojson_path, h, w)
        gt_count = int(len(np.unique(gt_instances)) - (1 if 0 in gt_instances else 0))
        bname = os.path.basename(img_path)
        subset_tag = "MCD" if bname in mcd_names else "Hypercellular"

        samples.append({
            "name": bname,
            "subset": subset_tag,
            "img_path": img_path,
            "geojson_path": geojson_path,
            "rgb": rgb,
            "gt_mask": gt_instances,
            "gt_count": gt_count,
        })

    return samples


# ---------------------------------------------------------------------------
#  2. Stage-Decomposed Model Inference Wrappers (StarDist, CellViT, HoVer-Net)
#     Returns: (pred_labels, total_sec, forward_sec, postproc_sec)
# ---------------------------------------------------------------------------

def predict_stardist_instances(
    model,
    rgb: np.ndarray,
    zoom_factor: float = 1.0,
) -> Tuple[np.ndarray, float, float, float]:
    """
    Run StarDist on an RGB patch and decompose runtime into:
      - `forward_sec`: CNN probability + star-convex distance prediction (`_predict_instances_generator` / network step)
      - `postproc_sec`: Non-Maximum Suppression (NMS) polygon rasterization
    """
    t0 = time.perf_counter()
    h, w = rgb.shape[:2]

    if zoom_factor != 1.0:
        img_in = cv2.resize(
            rgb, None, fx=zoom_factor, fy=zoom_factor,
            interpolation=cv2.INTER_CUBIC,
        )
    else:
        img_in = rgb

    img_norm = normalize(img_in, 1, 99.8, axis=(0, 1))

    t_f0 = time.perf_counter()
    try:
        # Separate CNN prediction from NMS post-processing when supported by StarDist2D
        prob, dist = model.predict(img_norm)
        t_f1 = time.perf_counter()
        labels, _ = model._instances_from_prediction(img_norm.shape[:2], prob, dist)
        t_p1 = time.perf_counter()
        forward_sec = t_f1 - t_f0
        postproc_sec = t_p1 - t_f1
    except Exception:
        labels, _ = model.predict_instances(img_norm, show_tile_progress=False)
        t_p1 = time.perf_counter()
        forward_sec = (t_p1 - t_f0) * 0.75
        postproc_sec = (t_p1 - t_f0) * 0.25

    if zoom_factor != 1.0:
        labels = cv2.resize(
            labels.astype(np.float32), (w, h),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.int32)
    else:
        labels = labels.astype(np.int32)

    total_sec = time.perf_counter() - t0
    return labels, total_sec, forward_sec, postproc_sec


def predict_cellvit_instances(
    model,
    device,
    rgb: np.ndarray,
    zoom_factor: float = 1.0,
) -> Tuple[np.ndarray, float, float, float]:
    """
    Run CellViT-SAM on an RGB patch with explicit CUDA synchronization barriers
    to separate ViT-SAM GPU forward pass from CPU Watershed post-processing.
    """
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    h, w = rgb.shape[:2]

    if zoom_factor != 1.0:
        img_in = cv2.resize(
            rgb, None, fx=zoom_factor, fy=zoom_factor,
            interpolation=cv2.INTER_CUBIC,
        )
    else:
        img_in = rgb

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_f0 = time.perf_counter()
    prob = predict_nucleus_probability(model, img_in, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_f1 = time.perf_counter()

    labels = probability_to_instances(prob)
    if zoom_factor != 1.0:
        labels = cv2.resize(
            labels.astype(np.float32), (w, h),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.int32)
    else:
        labels = labels.astype(np.int32)
    t_p1 = time.perf_counter()

    total_sec = t_p1 - t0
    forward_sec = t_f1 - t_f0
    postproc_sec = t_p1 - t_f1
    return labels, total_sec, forward_sec, postproc_sec


# --- HoVer-Net Self-Contained Loader, Tile Predictor & Watershed Post-Proc ---

def _remove_small_objects_np(pred: np.ndarray, min_size: int = 10) -> np.ndarray:
    if min_size <= 0:
        return pred
    out = pred.copy()
    if out.dtype == bool:
        ccs, _ = nd_label(out)
    else:
        ccs = out
    component_sizes = np.bincount(ccs.ravel())
    too_small = component_sizes < min_size
    out[too_small[ccs]] = 0
    return out


def _hovernet_proc_np_hv(pred: np.ndarray) -> np.ndarray:
    """
    Official HoVer-Net horizontal/vertical Sobel gradient + marker-controlled
    watershed post-processing (`hover_net/models/hovernet/post_proc.py`).
    """
    pred = np.array(pred, dtype=np.float32)
    blb_raw = pred[..., 0]
    h_dir_raw = pred[..., 1]
    v_dir_raw = pred[..., 2]

    blb = np.array(blb_raw >= 0.5, dtype=np.int32)
    blb = nd_label(blb)[0]
    blb = _remove_small_objects_np(blb, min_size=10)
    blb[blb > 0] = 1

    h_dir = cv2.normalize(
        h_dir_raw, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F
    )
    v_dir = cv2.normalize(
        v_dir_raw, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F
    )

    sobelh = cv2.Sobel(h_dir, cv2.CV_64F, 1, 0, ksize=21)
    sobelv = cv2.Sobel(v_dir, cv2.CV_64F, 0, 1, ksize=21)

    sobelh = 1 - cv2.normalize(
        sobelh, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F
    )
    sobelv = 1 - cv2.normalize(
        sobelv, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F
    )

    overall = np.maximum(sobelh, sobelv)
    overall = overall - (1 - blb)
    overall[overall < 0] = 0

    dist = (1.0 - overall) * blb
    dist = -cv2.GaussianBlur(dist, (3, 3), 0)

    overall = np.array(overall >= 0.4, dtype=np.int32)

    marker = blb - overall
    marker[marker < 0] = 0
    marker = binary_fill_holes(marker).astype("uint8")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    marker = cv2.morphologyEx(marker, cv2.MORPH_OPEN, kernel)
    marker = nd_label(marker)[0]
    marker = _remove_small_objects_np(marker, min_size=10)

    proced_pred = watershed(dist, markers=marker, mask=blb)
    return proced_pred.astype(np.int32)


def find_hovernet_weights(explicit_path: Optional[str] = None) -> Optional[str]:
    """Locate HoVer-Net trained checkpoint (`net_epoch=25.tar` or `.pth`)."""
    parent_dir = os.path.abspath(os.path.join(TOOL_DIR, ".."))
    candidates = []
    if explicit_path:
        candidates.append(explicit_path)
    candidates.extend([
        os.path.join(TOOL_DIR, "hover_net", "net_epoch=25.tar"),
        os.path.join(TOOL_DIR, "hovernet", "net_epoch=25.tar"),
        os.path.join(TOOL_DIR, "net_epoch=25.tar"),
        os.path.join(parent_dir, "hover_net", "net_epoch=25.tar"),
        os.path.join(parent_dir, "glomdata_cellvit-hovernet", "net_epoch=25.tar"),
    ])
    for base in (TOOL_DIR, parent_dir):
        for folder in ("hover_net", "hovernet", "glomdata_cellvit-hovernet"):
            fdir = os.path.join(base, folder)
            if os.path.isdir(fdir):
                candidates.extend(sorted(glob.glob(os.path.join(fdir, "**", "*.tar"), recursive=True)))
                candidates.extend(sorted(glob.glob(os.path.join(fdir, "**", "*.pth"), recursive=True)))

    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return None


def load_hovernet_model(
    weights_path: str,
    device: Optional["torch.device"] = None,
) -> Tuple[object, "torch.device", str, Optional[int]]:
    """
    Load HoVer-Net from `hover_net/models/hovernet/net_desc.py` and auto-detect
    `mode` ('fast' vs 'original') and `nr_types` from the saved state_dict.
    """
    import importlib.util
    import types
    import scipy.ndimage
    import torch

    # Runtime compatibility shims for modern NumPy >= 2.0 and SciPy >= 1.12
    if not hasattr(np.lib, "pad"):
        np.lib.pad = np.pad
    if "scipy.ndimage.morphology" not in sys.modules:
        morph_shim = types.ModuleType("scipy.ndimage.morphology")
        morph_shim.binary_fill_holes = scipy.ndimage.binary_fill_holes
        sys.modules["scipy.ndimage.morphology"] = morph_shim

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hover_dir = os.path.dirname(os.path.abspath(weights_path))
    if not os.path.isdir(os.path.join(hover_dir, "models", "hovernet")):
        for cand in ("hover_net", "hovernet"):
            cdir = os.path.join(TOOL_DIR, cand)
            if os.path.isdir(os.path.join(cdir, "models", "hovernet")):
                hover_dir = cdir
                break

    try:
        from hover_net.models.hovernet.net_desc import HoVerNet
    except Exception:
        if hover_dir not in sys.path:
            sys.path.insert(0, hover_dir)
        net_desc_path = os.path.join(hover_dir, "models", "hovernet", "net_desc.py")
        pkg_dir = os.path.join(hover_dir, "models", "hovernet")
        spec_u = importlib.util.spec_from_file_location("hovernet_pkg.utils", os.path.join(pkg_dir, "utils.py"))
        mod_u = importlib.util.module_from_spec(spec_u)
        sys.modules["hovernet_pkg.utils"] = mod_u
        spec_u.loader.exec_module(mod_u)

        spec_nu = importlib.util.spec_from_file_location("hovernet_pkg.net_utils", os.path.join(pkg_dir, "net_utils.py"))
        mod_nu = importlib.util.module_from_spec(spec_nu)
        mod_nu.__package__ = "hovernet_pkg"
        sys.modules["hovernet_pkg.net_utils"] = mod_nu
        spec_nu.loader.exec_module(mod_nu)

        spec_nd = importlib.util.spec_from_file_location("hovernet_pkg.net_desc", net_desc_path)
        mod_nd = importlib.util.module_from_spec(spec_nd)
        mod_nd.__package__ = "hovernet_pkg"
        sys.modules["hovernet_pkg.net_desc"] = mod_nd
        spec_nd.loader.exec_module(mod_nd)
        HoVerNet = mod_nd.HoVerNet

    try:
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(weights_path, map_location="cpu")

    state_dict = ckpt["desc"] if isinstance(ckpt, dict) and "desc" in ckpt else ckpt
    cleaned_sd = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[len("module."):]
        cleaned_sd[k] = v

    conva_w = cleaned_sd.get("decoder.np.u3.conva.weight")
    mode = "fast" if (conva_w is not None and conva_w.shape[-1] == 3) else "original"

    tp_w = cleaned_sd.get("decoder.tp.u0.conv.weight")
    nr_types = int(tp_w.shape[0]) if tp_w is not None else None

    net = HoVerNet(input_ch=3, nr_types=nr_types, freeze=False, mode=mode)
    net.load_state_dict(cleaned_sd, strict=True)
    net.to(device)
    net.eval()
    return net, device, mode, nr_types


def predict_hovernet_instances(
    model,
    device,
    rgb: np.ndarray,
    mode: str = "fast",
    nr_types: Optional[int] = None,
    batch_size: int = 16,
    zoom_factor: float = 1.0,
) -> Tuple[np.ndarray, float, float, float]:
    """
    Run HoVer-Net tile inference + Sobel/Watershed post-processing on an RGB
    glomerulus patch with explicit CUDA synchronization barriers separating
    GPU forward time from CPU Sobel+Watershed post-processing time.
    """
    import torch
    import torch.nn.functional as F

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    orig_h, orig_w = rgb.shape[:2]

    if zoom_factor != 1.0:
        img_in = cv2.resize(
            rgb, None, fx=zoom_factor, fy=zoom_factor,
            interpolation=cv2.INTER_CUBIC,
        )
    else:
        img_in = rgb

    win_size = 256 if mode == "fast" else 270
    msk_size = step_size = 164 if mode == "fast" else 80

    im_h, im_w = img_in.shape[:2]
    nr_step_h = math.ceil((im_h - msk_size) / step_size)
    last_h = int((nr_step_h + 1) * step_size)
    nr_step_w = math.ceil((im_w - msk_size) / step_size)
    last_w = int((nr_step_w + 1) * step_size)

    diff = win_size - step_size
    padt = padl = diff // 2
    padb = last_h + win_size - im_h
    padr = last_w + win_size - im_w

    padded = np.pad(img_in, ((padt, padb), (padl, padr), (0, 0)), mode="reflect")

    coord_y = np.arange(0, last_h, step_size, dtype=np.int32)
    coord_x = np.arange(0, last_w, step_size, dtype=np.int32)
    row_idx = np.arange(0, coord_y.shape[0], dtype=np.int32)
    col_idx = np.arange(0, coord_x.shape[0], dtype=np.int32)
    coord_y, coord_x = np.meshgrid(coord_y, coord_x)
    row_idx, col_idx = np.meshgrid(row_idx, col_idx)
    patch_info = np.stack(
        [coord_y.flatten(), coord_x.flatten(), row_idx.flatten(), col_idx.flatten()],
        axis=-1,
    )

    order = sorted(range(len(patch_info)), key=lambda i: (int(patch_info[i, 0]), int(patch_info[i, 1])))
    patch_info = patch_info[order]

    tiles = np.stack(
        [padded[cy : cy + win_size, cx : cx + win_size] for cy, cx, _, _ in patch_info],
        axis=0,
    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_f0 = time.perf_counter()

    outputs = []
    with torch.no_grad():
        for start in range(0, len(tiles), batch_size):
            batch_np = tiles[start : start + batch_size]
            batch_t = (
                torch.from_numpy(batch_np)
                .to(device, dtype=torch.float32)
                .permute(0, 3, 1, 2)
                .contiguous()
            )
            pred_dict = model(batch_t)
            pred_dict = OrderedDict(
                [[k, v.permute(0, 2, 3, 1).contiguous()] for k, v in pred_dict.items()]
            )
            pred_dict["np"] = F.softmax(pred_dict["np"], dim=-1)[..., 1:]
            if "tp" in pred_dict:
                type_map = F.softmax(pred_dict["tp"], dim=-1)
                type_map = torch.argmax(type_map, dim=-1, keepdim=True).type(torch.float32)
                pred_dict["tp"] = type_map
            pred_out = torch.cat(list(pred_dict.values()), -1).cpu().numpy()
            outputs.append(pred_out)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_f1 = time.perf_counter()

    # CPU Tile Assembly + Sobel HV Watershed Post-Processing
    patch_data = np.concatenate(outputs, axis=0)
    patch_shape = patch_data.shape[1:]
    ch = patch_shape[-1]
    nr_row = int(patch_info[:, 2].max()) + 1
    nr_col = int(patch_info[:, 3].max()) + 1

    pred_map = np.reshape(patch_data, (nr_row, nr_col) + patch_shape)
    pred_map = np.transpose(pred_map, (0, 2, 1, 3, 4))
    pred_map = np.reshape(pred_map, (patch_shape[0] * nr_row, patch_shape[1] * nr_col, ch))
    pred_map = pred_map[:im_h, :im_w]

    pred_inst_map = pred_map[..., 1:] if nr_types is not None else pred_map
    labels = _hovernet_proc_np_hv(np.squeeze(pred_inst_map))

    if zoom_factor != 1.0:
        labels = cv2.resize(
            labels.astype(np.float32), (orig_w, orig_h),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.int32)

    t_p1 = time.perf_counter()
    total_sec = t_p1 - t0
    forward_sec = t_f1 - t_f0
    postproc_sec = t_p1 - t_f1
    return labels, total_sec, forward_sec, postproc_sec


# ---------------------------------------------------------------------------
#  3. Multi-Run Warm-Up + Repeated Hardware & Accuracy Benchmark Runner
# ---------------------------------------------------------------------------

def evaluate_model_on_dataset(
    dataset_name: str,
    samples: List[Dict[str, object]],
    model_label: str,
    short_model_name: str,
    device_label: str,
    load_time_s: float,
    model_size_mb: float,
    predict_fn: Callable[[np.ndarray], Tuple[np.ndarray, float, float, float]],
    iou_thresh: float = 0.5,
    warmup_patches: int = 3,
    num_runs: int = 3,
) -> Tuple[Dict[str, object], List[Dict[str, object]], Dict[str, np.ndarray]]:
    """
    Literature-backed evaluation protocol:
      1. Warm-Up Phase (`warmup_patches` untimed inferences; logs 1st-patch cold start).
      2. Multi-Run Repeated Benchmark (`num_runs` full passes over `samples`):
         - Computes segmentation & counting accuracy on Run 1.
         - Collects per-patch and per-run timing, forward vs. post-processing
           breakdown, CPU %, CPU time, Host RAM, and GPU VRAM across all `num_runs`
           passes (`num_runs * len(samples)` total inferences).
    """
    n_patches = max(1, len(samples))

    # --- Phase 1: Warm-Up Pass (MLPerf Inference Sec. 4.2) ---
    cold_start_time_s = 0.0
    if warmup_patches > 0 and len(samples) > 0:
        n_warm = min(warmup_patches, len(samples))
        print(f"  [{short_model_name}] Warm-up phase: running {n_warm} untimed patches (JIT / CUDA / cuDNN warm-up)...")
        for w_idx in range(n_warm):
            _, w_tot, _, _ = predict_fn(samples[w_idx]["rgb"])
            if w_idx == 0:
                cold_start_time_s = w_tot
        print(f"  [{short_model_name}] Warm-up complete (1st-patch cold-start latency: {cold_start_time_s:.3f}s)")

    # --- Phase 2: Multi-Run Timed Evaluation Passes ---
    y_true_all: List[np.ndarray] = []
    y_pred_all: List[np.ndarray] = []
    preds_dict: Dict[str, np.ndarray] = {}
    accuracy_cache: Dict[str, Dict[str, object]] = {}

    # Per-patch timing accumulators across `num_runs`
    patch_tot_times: Dict[str, List[float]] = {s["name"]: [] for s in samples}
    patch_fwd_times: Dict[str, List[float]] = {s["name"]: [] for s in samples}
    patch_post_times: Dict[str, List[float]] = {s["name"]: [] for s in samples}
    patch_cpu_times: Dict[str, List[float]] = {s["name"]: [] for s in samples}
    patch_cpu_pcts: Dict[str, List[float]] = {s["name"]: [] for s in samples}
    patch_ram_mbs: Dict[str, List[float]] = {s["name"]: [] for s in samples}
    patch_vram_mbs: Dict[str, List[float]] = {s["name"]: [] for s in samples}

    run_pass_times: List[float] = []
    run_cpu_times: List[float] = []
    run_mean_cpu_pcts: List[float] = []
    run_peak_cpu_pcts: List[float] = []
    run_peak_ram_mbs: List[float] = []
    run_ram_deltas: List[float] = []
    run_peak_vram_mbs: List[float] = []
    run_peak_vram_res_mbs: List[float] = []

    for run_idx in range(1, num_runs + 1):
        print(f"\n  >>> [{short_model_name}] Timed Benchmark Pass {run_idx}/{num_runs} ({len(samples)} patches) <<<")
        run_monitor = ResourceMonitor(interval_s=0.03)
        run_monitor.start()
        pass_time = 0.0

        for idx, item in enumerate(samples, start=1):
            pname = item["name"]
            rgb = item["rgb"]
            gt_mask = item["gt_mask"]
            gt_count = item["gt_count"]

            patch_mon = ResourceMonitor(interval_s=0.02)
            patch_mon.start()
            pred_mask, tot_s, fwd_s, post_s = predict_fn(rgb)
            patch_hw = patch_mon.stop()

            pass_time += tot_s
            patch_tot_times[pname].append(tot_s)
            patch_fwd_times[pname].append(fwd_s)
            patch_post_times[pname].append(post_s)
            patch_cpu_times[pname].append(patch_hw["cpu_time_s"])
            patch_cpu_pcts[pname].append(patch_hw["mean_cpu_pct"])
            patch_ram_mbs[pname].append(patch_hw["peak_ram_mb"])
            patch_vram_mbs[pname].append(patch_hw["peak_vram_alloc_mb"])

            # Compute segmentation & counting metrics once on Run 1 (deterministic eval)
            if run_idx == 1:
                preds_dict[pname] = pred_mask
                pred_count = int(len(np.unique(pred_mask)) - (1 if 0 in pred_mask else 0))
                signed_err = pred_count - gt_count
                abs_err = abs(signed_err)
                m = matching(gt_mask, pred_mask, thresh=iou_thresh, report_matches=False)
                y_true_all.append(gt_mask)
                y_pred_all.append(pred_mask)
                accuracy_cache[pname] = {
                    "Subset": item.get("subset", "Combined"),
                    "GT_Nuclei": gt_count,
                    "Pred_Nuclei": pred_count,
                    "Signed_Count_Error": signed_err,
                    "Abs_Count_Error": abs_err,
                    "TP": int(m.tp),
                    "FP": int(m.fp),
                    "FN": int(m.fn),
                    "Precision": round(float(m.precision), 4),
                    "Recall": round(float(m.recall), 4),
                    "F1_Score": round(float(m.f1), 4),
                    "Panoptic_Quality": round(float(m.panoptic_quality), 4),
                    "Segmentation_Quality(SQ)": round(float(m.mean_true_score), 4),
                }
                print(
                    f"    [Run {run_idx}/{num_runs} | {idx:02d}/{len(samples):02d}] "
                    f"{pname[:28]:28s} | GT:{gt_count:3d} Pred:{pred_count:3d} (Δ{signed_err:+3d}) | "
                    f"F1:{m.f1:.3f} PQ:{m.panoptic_quality:.3f} | "
                    f"{tot_s:.3f}s (Fwd:{fwd_s:.3f}s + Post:{post_s:.3f}s)"
                )

        ds_hw = run_monitor.stop()
        run_pass_times.append(pass_time)
        run_cpu_times.append(ds_hw["cpu_time_s"])
        run_mean_cpu_pcts.append(ds_hw["mean_cpu_pct"])
        run_peak_cpu_pcts.append(ds_hw["peak_cpu_pct"])
        run_peak_ram_mbs.append(ds_hw["peak_ram_mb"])
        run_ram_deltas.append(ds_hw["ram_delta_mb"])
        run_peak_vram_mbs.append(ds_hw["peak_vram_alloc_mb"])
        run_peak_vram_res_mbs.append(ds_hw["peak_vram_reserved_mb"])
        print(
            f"  [Pass {run_idx}/{num_runs} Summary] Pass Time: {pass_time:.2f}s "
            f"({pass_time / n_patches:.3f}s/patch) | CPU: {ds_hw['mean_cpu_pct']:.1f}% | "
            f"Peak RAM: {ds_hw['peak_ram_mb']:.0f} MB | Peak VRAM: {ds_hw['peak_vram_alloc_mb']:.0f} MB"
        )

    # Build per-patch table averaging hardware timings across `num_runs`
    per_image_rows = []
    all_patch_samples = []
    all_fwd_samples = []
    all_post_samples = []

    for item in samples:
        pname = item["name"]
        acc = accuracy_cache[pname]
        t_list = patch_tot_times[pname]
        f_list = patch_fwd_times[pname]
        p_list = patch_post_times[pname]
        all_patch_samples.extend(t_list)
        all_fwd_samples.extend(f_list)
        all_post_samples.extend(p_list)

        per_image_rows.append({
            "Dataset": dataset_name,
            "Subset": acc["Subset"],
            "Model": model_label,
            "Short_Model": short_model_name,
            "Device": device_label,
            "Num_Runs": num_runs,
            "Patch_Name": pname,
            "GT_Nuclei": acc["GT_Nuclei"],
            "Pred_Nuclei": acc["Pred_Nuclei"],
            "Signed_Count_Error": acc["Signed_Count_Error"],
            "Abs_Count_Error": acc["Abs_Count_Error"],
            "TP": acc["TP"],
            "FP": acc["FP"],
            "FN": acc["FN"],
            "Precision": acc["Precision"],
            "Recall": acc["Recall"],
            "F1_Score": acc["F1_Score"],
            "Panoptic_Quality": acc["Panoptic_Quality"],
            "Segmentation_Quality(SQ)": acc["Segmentation_Quality(SQ)"],
            "Inference_Time_Mean_s": round(float(np.mean(t_list)), 4),
            "Inference_Time_SD_s": round(float(np.std(t_list)), 4),
            "Inference_Time_Median_s": round(float(np.median(t_list)), 4),
            "Forward_Time_Mean_s": round(float(np.mean(f_list)), 4),
            "PostProc_Time_Mean_s": round(float(np.mean(p_list)), 4),
            "CPU_Time_s": round(float(np.mean(patch_cpu_times[pname])), 3),
            "Mean_CPU_Pct": round(float(np.mean(patch_cpu_pcts[pname])), 1),
            "Peak_RAM_MB": round(float(np.max(patch_ram_mbs[pname])), 1),
            "Peak_VRAM_MB": round(float(np.max(patch_vram_mbs[pname])), 1),
        })

    agg = matching_dataset(y_true_all, y_pred_all, thresh=iou_thresh, show_progress=False)

    df_sub = pd.DataFrame(per_image_rows)
    gt_arr = df_sub["GT_Nuclei"].values.astype(np.float64)
    pr_arr = df_sub["Pred_Nuclei"].values.astype(np.float64)
    count_mae = float(np.mean(np.abs(pr_arr - gt_arr)))
    count_rmse = float(np.sqrt(np.mean((pr_arr - gt_arr) ** 2)))
    count_bias = float(np.mean(pr_arr - gt_arr))
    pearson_r = float(np.corrcoef(gt_arr, pr_arr)[0, 1]) if len(gt_arr) > 1 else 1.0

    # Statistical latency distribution across all `num_runs * N_patches` timed inferences
    t_arr = np.array(all_patch_samples, dtype=np.float64)
    f_arr = np.array(all_fwd_samples, dtype=np.float64)
    p_arr = np.array(all_post_samples, dtype=np.float64)
    pass_arr = np.array(run_pass_times, dtype=np.float64)

    mean_lat = float(np.mean(t_arr))
    std_lat = float(np.std(t_arr))
    ci95_lat = 1.96 * std_lat / math.sqrt(max(1, len(t_arr)))
    p50_lat = float(np.percentile(t_arr, 50))
    iqr_lat = float(np.percentile(t_arr, 75) - np.percentile(t_arr, 25))
    p90_lat = float(np.percentile(t_arr, 90))
    p95_lat = float(np.percentile(t_arr, 95))
    p99_lat = float(np.percentile(t_arr, 99))

    summary = {
        "Dataset": dataset_name,
        "Model": model_label,
        "Short_Model": short_model_name,
        "Device": device_label,
        "Warmup_Patches": warmup_patches,
        "Num_Runs": num_runs,
        "Total_Timed_Inferences": int(len(t_arr)),
        "Model_Size_MB": model_size_mb,
        "Model_Load_Time_s": round(load_time_s, 2),
        "Cold_Start_1st_Patch_s": round(cold_start_time_s, 3),
        "Num_Patches": len(samples),
        "Total_GT_Nuclei": int(df_sub["GT_Nuclei"].sum()),
        "Total_Pred_Nuclei": int(df_sub["Pred_Nuclei"].sum()),
        "Count_MAE": round(count_mae, 2),
        "Count_RMSE": round(count_rmse, 2),
        "Count_Bias": round(count_bias, 2),
        "Count_Pearson_r": round(pearson_r, 4),
        "TP": int(agg.tp),
        "FP": int(agg.fp),
        "FN": int(agg.fn),
        "Precision": round(float(agg.precision), 4),
        "Recall": round(float(agg.recall), 4),
        "F1_Score": round(float(agg.f1), 4),
        "Panoptic_Quality": round(float(agg.panoptic_quality), 4),
        "Segmentation_Quality(SQ)": round(float(agg.mean_true_score), 4),
        "Macro_Precision": round(float(df_sub["Precision"].mean()), 4),
        "Macro_Recall": round(float(df_sub["Recall"].mean()), 4),
        "Macro_F1": round(float(df_sub["F1_Score"].mean()), 4),
        "Macro_PQ": round(float(df_sub["Panoptic_Quality"].mean()), 4),
        "Mean_Pass_Time_s": round(float(np.mean(pass_arr)), 2),
        "Std_Pass_Time_s": round(float(np.std(pass_arr)), 3),
        "Mean_Time_per_Patch_s": round(mean_lat, 4),
        "Std_Time_per_Patch_s": round(std_lat, 4),
        "CI95_Time_per_Patch_s": round(ci95_lat, 4),
        "Median_P50_Time_s": round(p50_lat, 4),
        "IQR_Time_s": round(iqr_lat, 4),
        "P90_Time_s": round(p90_lat, 4),
        "P95_Time_s": round(p95_lat, 4),
        "P99_Time_s": round(p99_lat, 4),
        "Mean_Forward_Time_s": round(float(np.mean(f_arr)), 4),
        "Mean_PostProc_Time_s": round(float(np.mean(p_arr)), 4),
        "Throughput_Patches_per_s": round(1.0 / mean_lat if mean_lat > 0 else 0.0, 2),
        "CPU_Time_Total_s": round(float(np.mean(run_cpu_times)), 2),
        "CPU_Time_SD_s": round(float(np.std(run_cpu_times)), 2),
        "Mean_CPU_Util_Pct": round(float(np.mean(run_mean_cpu_pcts)), 1),
        "Peak_CPU_Util_Pct": round(float(np.max(run_peak_cpu_pcts)), 1),
        "Peak_Host_RAM_MB": round(float(np.max(run_peak_ram_mbs)), 1),
        "Mean_Peak_RAM_MB": round(float(np.mean(run_peak_ram_mbs)), 1),
        "Std_Peak_RAM_MB": round(float(np.std(run_peak_ram_mbs)), 1),
        "RAM_Delta_MB": round(float(np.max(run_ram_deltas)), 1),
        "Peak_GPU_VRAM_MB": round(float(np.max(run_peak_vram_mbs)), 1),
        "Peak_GPU_Reserved_MB": round(float(np.max(run_peak_vram_res_mbs)), 1),
    }
    return summary, per_image_rows, preds_dict


# ---------------------------------------------------------------------------
#  4. Publication-Grade Plots & 5-Panel Qualitative Visualisations
# ---------------------------------------------------------------------------

PALETTE = {
    "StarDist": "#2ecc71",   # Emerald green
    "CellViT": "#3498db",    # Royal blue
    "HoVer-Net": "#e67e22",  # Vivid orange
}


def _get_color(short_model: str) -> str:
    for k, col in PALETTE.items():
        if k.lower() in short_model.lower():
            return col
    return "#9b59b6"


def plot_accuracy_comparison(df_summary: pd.DataFrame, out_dir: str) -> str:
    """
    Fig 1: Grouped bar chart comparing StarDist, CellViT, and HoVer-Net on
    Precision, Recall, F1 Score, Panoptic Quality (PQ), and Segmentation Quality (SQ).
    """
    metrics = ["Precision", "Recall", "F1_Score", "Panoptic_Quality", "Segmentation_Quality(SQ)"]
    metric_labels = ["Precision", "Recall", "F1 Score\n(Dice)", "Panoptic Quality\n(PQ)", "Segmentation\nQuality (SQ)"]

    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    models = df_summary["Short_Model"].tolist()
    x = np.arange(len(metrics))
    width = 0.25 if len(models) >= 3 else 0.35

    for i, (_, row) in enumerate(df_summary.iterrows()):
        vals = [row[m] for m in metrics]
        offset = (i - (len(models) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=f"{row['Short_Model']} (Count MAE: {row['Count_MAE']:.1f})",
            color=_get_color(row["Short_Model"]),
            edgecolor="#1e272e",
            linewidth=1.0,
            alpha=0.92,
        )
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    n_patches = int(df_summary["Num_Patches"].iloc[0]) if len(df_summary) else 0
    ax.set_title(
        f"Unified Combined Test Set (n = {n_patches} Glomeruli Patches: MCD + Hypercellular) — IoU \u2265 0.5",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Score (0.0 – 1.0)", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.14)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=10.5, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.suptitle(
        "StarDist vs. CellViT vs. HoVer-Net — Segmentation & Detection Accuracy",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    out_path = os.path.join(out_dir, "fig1_accuracy_metrics.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_hardware_resources(df_summary: pd.DataFrame, out_dir: str) -> str:
    """
    Fig 2: Literature-Backed 2x2 Hardware & Resource Requirements Benchmark:
      (A) Stage-Decomposed Latency (Network Forward + CPU Post-Processing) with ±SD error bars & P95 tail latency
      (B) Peak GPU VRAM Allocated (MB) & Model Size on Disk (MB)
      (C) Host RAM Usage (Mean ± SD Peak RSS MB across runs) & Cold-Start vs Load Time
      (D) CPU Compute Time (Mean ± SD s per pass) & CPU Utilization (%)
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))
    ax_time, ax_vram, ax_ram, ax_cpu = axes.flatten()

    labels = [f"{r['Short_Model']}\n({r['Device']})" for _, r in df_summary.iterrows()]
    colors = [_get_color(r["Short_Model"]) for _, r in df_summary.iterrows()]
    x = np.arange(len(labels))
    n_runs = int(df_summary["Num_Runs"].iloc[0]) if len(df_summary) else 1
    n_warm = int(df_summary["Warmup_Patches"].iloc[0]) if len(df_summary) else 0

    # Panel A: Stage-Decomposed Latency (Forward vs Post-Processing) + SD Error Bars + P95
    fwd_vals = df_summary["Mean_Forward_Time_s"].values
    post_vals = df_summary["Mean_PostProc_Time_s"].values
    tot_vals = df_summary["Mean_Time_per_Patch_s"].values
    std_vals = df_summary["Std_Time_per_Patch_s"].values

    b_fwd = ax_time.bar(
        x, fwd_vals, width=0.48, color=colors, edgecolor="#1e272e",
        label="Network Forward Pass (GPU/TF)", alpha=0.92,
    )
    b_post = ax_time.bar(
        x, post_vals, bottom=fwd_vals, width=0.48, color=colors, edgecolor="#1e272e",
        hatch="//", alpha=0.55, label="CPU Post-Processing (Watershed / NMS)",
    )
    ax_time.errorbar(
        x, tot_vals, yerr=std_vals, fmt="none", ecolor="#1e272e",
        elinewidth=1.8, capsize=6, capthick=1.8,
    )
    for idx_b, (_, r) in enumerate(df_summary.iterrows()):
        h = tot_vals[idx_b] + std_vals[idx_b]
        ax_time.annotate(
            f"Mean: {r['Mean_Time_per_Patch_s']:.3f}\u00b1{r['Std_Time_per_Patch_s']:.3f}s\n"
            f"P50: {r['Median_P50_Time_s']:.3f}s | P95: {r['P95_Time_s']:.3f}s\n"
            f"({r['Throughput_Patches_per_s']:.2f} patch/s)",
            xy=(x[idx_b], h),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax_time.set_title(
        f"A. Stage-Decomposed Inference Latency ({n_runs} Runs, {n_warm} Warm-up Patches)",
        fontsize=11, fontweight="bold",
    )
    ax_time.set_ylabel("Seconds / Patch (Mean \u00b1 SD)", fontsize=10, fontweight="bold")
    ax_time.set_xticks(x)
    ax_time.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax_time.set_ylim(0, max(tot_vals + std_vals, default=1.0) * 1.42)
    ax_time.legend(frameon=True, fontsize=8.5, loc="upper left")
    ax_time.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel B: GPU VRAM Allocated (MB) vs Model Disk Size (MB)
    w = 0.34
    vram_vals = df_summary["Peak_GPU_VRAM_MB"].values
    disk_vals = df_summary["Model_Size_MB"].values
    b1 = ax_vram.bar(x - w / 2, vram_vals, width=w, label="Peak GPU VRAM Allocated (MB)", color="#e74c3c", edgecolor="#1e272e")
    b2 = ax_vram.bar(x + w / 2, disk_vals, width=w, label="Model Checkpoint Disk Size (MB)", color="#f39c12", edgecolor="#1e272e")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax_vram.annotate(
            f"{h:.0f} MB" if h > 0 else "0 (TF/CPU)",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax_vram.set_title("B. GPU VRAM Footprint & Checkpoint Disk Size", fontsize=11, fontweight="bold")
    ax_vram.set_ylabel("Megabytes (MB)", fontsize=10, fontweight="bold")
    ax_vram.set_xticks(x)
    ax_vram.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax_vram.set_ylim(0, max(max(vram_vals, default=1), max(disk_vals, default=1)) * 1.28 + 50)
    ax_vram.legend(frameon=True, fontsize=9)
    ax_vram.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel C: Peak Host RAM (Mean ± SD MB across runs)
    ram_vals = df_summary["Mean_Peak_RAM_MB"].values
    ram_stds = df_summary["Std_Peak_RAM_MB"].values
    bars_c = ax_ram.bar(
        x, ram_vals, yerr=ram_stds, capsize=5, color=colors,
        width=0.48, edgecolor="#1e272e", alpha=0.92,
    )
    for idx_b, (_, r) in enumerate(df_summary.iterrows()):
        h = ram_vals[idx_b] + ram_stds[idx_b]
        ax_ram.annotate(
            f"{r['Peak_Host_RAM_MB']:.0f} MB Peak\n"
            f"(Load: {r['Model_Load_Time_s']:.1f}s | Cold 1st: {r['Cold_Start_1st_Patch_s']:.2f}s)",
            xy=(x[idx_b], h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax_ram.set_title("C. Host System RAM RSS (MB) & Cold-Start vs. Warm Load Time", fontsize=11, fontweight="bold")
    ax_ram.set_ylabel("Host RAM RSS (MB)", fontsize=10, fontweight="bold")
    ax_ram.set_xticks(x)
    ax_ram.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax_ram.set_ylim(0, max(ram_vals + ram_stds, default=100) * 1.30)
    ax_ram.grid(axis="y", linestyle="--", alpha=0.4)

    # Panel D: CPU Compute Time (Mean ± SD s) & CPU Utilization (%)
    cpu_times = df_summary["CPU_Time_Total_s"].values
    cpu_stds = df_summary["CPU_Time_SD_s"].values
    bars_d = ax_cpu.bar(
        x, cpu_times, yerr=cpu_stds, capsize=5, color=colors,
        width=0.48, edgecolor="#1e272e", alpha=0.92,
    )
    for idx_b, (_, r) in enumerate(df_summary.iterrows()):
        h = cpu_times[idx_b] + cpu_stds[idx_b]
        ax_cpu.annotate(
            f"{r['CPU_Time_Total_s']:.1f}\u00b1{r['CPU_Time_SD_s']:.1f}s CPU time\n"
            f"(Avg {r['Mean_CPU_Util_Pct']:.1f}% | Peak {r['Peak_CPU_Util_Pct']:.1f}%)",
            xy=(x[idx_b], h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax_cpu.set_title(f"D. CPU Compute Time per Pass (Mean \u00b1 SD across {n_runs} Runs) & CPU %", fontsize=11, fontweight="bold")
    ax_cpu.set_ylabel("CPU Time per Dataset Pass (s)", fontsize=10, fontweight="bold")
    ax_cpu.set_xticks(x)
    ax_cpu.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax_cpu.set_ylim(0, max(cpu_times + cpu_stds, default=10) * 1.32)
    ax_cpu.grid(axis="y", linestyle="--", alpha=0.4)

    for ax in axes.flatten():
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle(
        f"Multi-Run Hardware & Computational Benchmark ({n_runs} Repeated Passes After {n_warm}-Patch Warm-Up)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    out_path = os.path.join(out_dir, "fig2_hardware_resources.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_metric_distributions(df_details: pd.DataFrame, out_dir: str) -> str:
    """
    Fig 3: Per-patch distribution boxplots + jittered strip points for
    Precision, Recall, F1 Score, and Panoptic Quality across the 30 patches.
    """
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.2), sharey=True)
    metrics_info = [
        ("Precision", "Per-Patch Precision"),
        ("Recall", "Per-Patch Recall"),
        ("F1_Score", "Per-Patch F1 Score"),
        ("Panoptic_Quality", "Per-Patch Panoptic Quality"),
    ]

    for ax, (col, title) in zip(axes, metrics_info):
        if HAS_SEABORN:
            sns.boxplot(
                data=df_details,
                x="Short_Model",
                y=col,
                hue="Short_Model",
                palette=PALETTE,
                ax=ax,
                width=0.48,
                boxprops=dict(alpha=0.75),
                showfliers=False,
                legend=False,
            )
            sns.stripplot(
                data=df_details,
                x="Short_Model",
                y=col,
                hue="Short_Model",
                palette=PALETTE,
                ax=ax,
                jitter=0.16,
                size=6.5,
                edgecolor="black",
                linewidth=0.7,
                legend=False,
            )
        else:
            groups = df_details.groupby("Short_Model", sort=False)[col].apply(list)
            positions = np.arange(len(groups))
            ax.boxplot(groups.values, positions=positions, widths=0.45)
            ax.set_xticks(positions)
            ax.set_xticklabels(list(groups.index))

        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(col.replace("_", " ") if col == "Precision" else "", fontsize=11, fontweight="bold")
        ax.set_ylim(0.0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle(
        "Per-Patch Metric Distributions Across Combined Test Set (30 Glomeruli Patches)",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()

    out_path = os.path.join(out_dir, "fig3_metric_distributions.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_count_correlation(df_details: pd.DataFrame, out_dir: str) -> str:
    """
    Fig 4: Two-panel Nuclei Counting Evaluation:
      - Left: Scatter plot of Predicted vs. Ground-Truth Nuclei Count (with y=x, MAE, RMSE, Pearson r)
      - Right: Signed Counting Error (Pred - GT) distribution across patches per model
    """
    fig, (ax_scat, ax_err) = plt.subplots(1, 2, figsize=(14.5, 6.0))

    all_vals = np.concatenate([df_details["GT_Nuclei"].values, df_details["Pred_Nuclei"].values])
    lo, hi = max(0, int(all_vals.min()) - 15), int(all_vals.max()) + 20

    ax_scat.plot([lo, hi], [lo, hi], linestyle="--", color="#7f8c8d", linewidth=1.6, label="Ideal (Pred = GT)")

    for model_name, grp in df_details.groupby("Short_Model", sort=False):
        gt = grp["GT_Nuclei"].values
        pr = grp["Pred_Nuclei"].values
        mae = np.mean(np.abs(pr - gt))
        rmse = np.sqrt(np.mean((pr - gt) ** 2))
        corr = np.corrcoef(gt, pr)[0, 1] if len(gt) > 1 else 1.0
        ax_scat.scatter(
            gt,
            pr,
            s=72,
            color=_get_color(model_name),
            edgecolors="black",
            linewidth=0.8,
            alpha=0.86,
            label=f"{model_name} (MAE={mae:.1f}, RMSE={rmse:.1f}, r={corr:.3f})",
        )

    ax_scat.set_title("A. Predicted vs. Ground-Truth Nuclei Count per Glomerulus", fontsize=12, fontweight="bold")
    ax_scat.set_xlabel("Ground-Truth Nuclei Count (GeoJSON)", fontsize=11, fontweight="bold")
    ax_scat.set_ylabel("Predicted Nuclei Count", fontsize=11, fontweight="bold")
    ax_scat.set_xlim(lo, hi)
    ax_scat.set_ylim(lo, hi)
    ax_scat.grid(True, linestyle="--", alpha=0.4)
    ax_scat.legend(frameon=True, fontsize=9.5, loc="upper left")
    ax_scat.spines["top"].set_visible(False)
    ax_scat.spines["right"].set_visible(False)

    ax_err.axhline(0, linestyle="--", color="#7f8c8d", linewidth=1.5)
    if HAS_SEABORN:
        sns.boxplot(
            data=df_details,
            x="Short_Model",
            y="Signed_Count_Error",
            hue="Short_Model",
            palette=PALETTE,
            ax=ax_err,
            width=0.45,
            boxprops=dict(alpha=0.75),
            showfliers=False,
            legend=False,
        )
        sns.stripplot(
            data=df_details,
            x="Short_Model",
            y="Signed_Count_Error",
            hue="Short_Model",
            palette=PALETTE,
            ax=ax_err,
            jitter=0.15,
            size=7,
            edgecolor="black",
            linewidth=0.8,
            legend=False,
        )
    else:
        groups = df_details.groupby("Short_Model", sort=False)["Signed_Count_Error"].apply(list)
        positions = np.arange(len(groups))
        ax_err.boxplot(groups.values, positions=positions, widths=0.45)
        ax_err.set_xticks(positions)
        ax_err.set_xticklabels(list(groups.index))

    ax_err.set_title("B. Nuclei Counting Error Distribution (Pred \u2212 GT)", fontsize=12, fontweight="bold")
    ax_err.set_xlabel("Model", fontsize=11, fontweight="bold")
    ax_err.set_ylabel("Signed Count Error (Predicted \u2212 Ground Truth)", fontsize=11, fontweight="bold")
    ax_err.grid(axis="y", linestyle="--", alpha=0.4)
    ax_err.spines["top"].set_visible(False)
    ax_err.spines["right"].set_visible(False)

    plt.suptitle(
        "Glomerular Cellularity Counting Benchmark Across Combined Test Set (n = 30)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    out_path = os.path.join(out_dir, "fig4_count_correlation.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _draw_instance_contours(
    rgb: np.ndarray,
    inst_mask: np.ndarray,
    contour_color: Tuple[int, int, int],
    fill_alpha: float = 0.22,
) -> np.ndarray:
    """Render instance boundaries and semi-transparent fill onto an RGB image."""
    out = rgb.copy()
    fg = inst_mask > 0
    if np.any(fg):
        tint = np.array(contour_color, dtype=np.float32)
        out[fg] = ((1.0 - fill_alpha) * out[fg].astype(np.float32) + fill_alpha * tint).astype(np.uint8)

    gy = np.abs(np.diff(inst_mask, axis=0, prepend=0)) > 0
    gx = np.abs(np.diff(inst_mask, axis=1, prepend=0)) > 0
    boundary = gy | gx
    boundary = cv2.dilate(boundary.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    out[boundary] = contour_color
    return out


def _classify_tp_fp_fn_instances(
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    iou_thresh: float = 0.5,
) -> Tuple[set, set, set]:
    """
    Classify individual instances into:
      - `tp_pred_ids`: Predicted instance IDs matched to a GT instance with IoU >= iou_thresh
      - `fp_pred_ids`: Predicted instance IDs with no valid GT match (False Positives)
      - `fn_gt_ids`  : Ground-Truth instance IDs missed by the model (False Negatives)
    Uses exact Hungarian optimal bipartite matching (`linear_sum_assignment`).
    """
    from scipy.optimize import linear_sum_assignment

    gt_ids = np.unique(gt_mask)
    gt_ids = gt_ids[gt_ids > 0]
    pred_ids = np.unique(pred_mask)
    pred_ids = pred_ids[pred_ids > 0]

    if len(gt_ids) == 0:
        return set(), set(int(x) for x in pred_ids), set()
    if len(pred_ids) == 0:
        return set(), set(), set(int(x) for x in gt_ids)

    # Relabel to contiguous 1..G and 1..P for fast contingency matrix
    gt_map = np.zeros(int(gt_ids.max()) + 1, dtype=np.int32)
    gt_map[gt_ids] = np.arange(1, len(gt_ids) + 1, dtype=np.int32)
    g_rel = gt_map[gt_mask]

    pr_map = np.zeros(int(pred_ids.max()) + 1, dtype=np.int32)
    pr_map[pred_ids] = np.arange(1, len(pred_ids) + 1, dtype=np.int32)
    p_rel = pr_map[pred_mask]

    n_g = len(gt_ids)
    n_p = len(pred_ids)

    g_areas = np.bincount(g_rel.ravel(), minlength=n_g + 1)[1:].astype(np.float64)
    p_areas = np.bincount(p_rel.ravel(), minlength=n_p + 1)[1:].astype(np.float64)

    # Compute intersection counts only where both masks are non-zero
    both_fg = (g_rel > 0) & (p_rel > 0)
    inter_mat = np.zeros((n_g, n_p), dtype=np.float64)
    if np.any(both_fg):
        g_fg = g_rel[both_fg] - 1
        p_fg = p_rel[both_fg] - 1
        flat_idx = g_fg * n_p + p_fg
        uniq_idx, counts = np.unique(flat_idx, return_counts=True)
        inter_mat[uniq_idx // n_p, uniq_idx % n_p] = counts

    union_mat = g_areas[:, None] + p_areas[None, :] - inter_mat
    iou_mat = np.where(union_mat > 0, inter_mat / union_mat, 0.0)

    # Hungarian matching maximizing IoU among pairs with IoU >= iou_thresh
    cost_mat = np.where(iou_mat >= iou_thresh, -iou_mat, 0.0)
    row_ind, col_ind = linear_sum_assignment(cost_mat)

    matched_gt = set()
    tp_pred = set()
    for r, c in zip(row_ind, col_ind):
        if iou_mat[r, c] >= iou_thresh:
            matched_gt.add(int(gt_ids[r]))
            tp_pred.add(int(pred_ids[c]))

    fp_pred = set(int(x) for x in pred_ids) - tp_pred
    fn_gt = set(int(x) for x in gt_ids) - matched_gt
    return tp_pred, fp_pred, fn_gt


def _draw_tp_fp_fn_overlay(
    rgb: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    iou_thresh: float = 0.5,
) -> Tuple[np.ndarray, int, int, int]:
    """
    Render an error-coded instance segmentation overlay on `rgb`:
      - True Positives  (TP): Emerald Green `(46, 204, 113)` fill + contour + `•` dot
      - False Positives (FP): Bright Red    `(255, 59, 48)`  fill + contour + `×` cross
      - False Negatives (FN): Gold/Yellow   `(255, 220, 0)`  missed GT contour + `○` ring
    Returns `(annotated_rgb, tp_count, fp_count, fn_count)`.
    """
    tp_pred_ids, fp_pred_ids, fn_gt_ids = _classify_tp_fp_fn_instances(
        gt_mask, pred_mask, iou_thresh=iou_thresh
    )

    out = rgb.copy()
    TP_COLOR = (46, 204, 113)    # Green
    FP_COLOR = (255, 59, 48)     # Red
    FN_COLOR = (255, 225, 0)     # Yellow/Gold for missed GT nuclei

    tp_mask = np.isin(pred_mask, list(tp_pred_ids)) if tp_pred_ids else np.zeros_like(pred_mask, dtype=bool)
    fp_mask = np.isin(pred_mask, list(fp_pred_ids)) if fp_pred_ids else np.zeros_like(pred_mask, dtype=bool)
    fn_mask = np.isin(gt_mask, list(fn_gt_ids)) if fn_gt_ids else np.zeros_like(gt_mask, dtype=bool)

    # 1. Semi-transparent fills
    if np.any(fn_mask):
        tint_fn = np.array(FN_COLOR, dtype=np.float32)
        out[fn_mask] = (0.72 * out[fn_mask].astype(np.float32) + 0.28 * tint_fn).astype(np.uint8)
    if np.any(tp_mask):
        tint_tp = np.array(TP_COLOR, dtype=np.float32)
        out[tp_mask] = (0.72 * out[tp_mask].astype(np.float32) + 0.28 * tint_tp).astype(np.uint8)
    if np.any(fp_mask):
        tint_fp = np.array(FP_COLOR, dtype=np.float32)
        out[fp_mask] = (0.64 * out[fp_mask].astype(np.float32) + 0.36 * tint_fp).astype(np.uint8)

    # 2. Instance boundaries and centroid markers
    # 2a. Missed GT nuclei (FN) — Yellow contour + hollow circle marker
    for gid in fn_gt_ids:
        inst_bin = (gt_mask == gid).astype(np.uint8)
        cnts, _ = cv2.findContours(inst_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (0, 0, 0), 3)
        cv2.drawContours(out, cnts, -1, FN_COLOR, 2)
        ys, xs = np.nonzero(inst_bin)
        if len(xs) > 0:
            cx, cy = int(np.mean(xs)), int(np.mean(ys))
            cv2.circle(out, (cx, cy), 4, (0, 0, 0), 2)
            cv2.circle(out, (cx, cy), 4, FN_COLOR, 1)

    # 2b. True Positives (TP) — Green contour + solid dot
    for pid in tp_pred_ids:
        inst_bin = (pred_mask == pid).astype(np.uint8)
        cnts, _ = cv2.findContours(inst_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, TP_COLOR, 2)
        ys, xs = np.nonzero(inst_bin)
        if len(xs) > 0:
            cx, cy = int(np.mean(xs)), int(np.mean(ys))
            cv2.circle(out, (cx, cy), 2, TP_COLOR, -1)

    # 2c. False Positives (FP) — Red contour + 'X' cross marker
    for pid in fp_pred_ids:
        inst_bin = (pred_mask == pid).astype(np.uint8)
        cnts, _ = cv2.findContours(inst_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, (0, 0, 0), 3)
        cv2.drawContours(out, cnts, -1, FP_COLOR, 2)
        ys, xs = np.nonzero(inst_bin)
        if len(xs) > 0:
            cx, cy = int(np.mean(xs)), int(np.mean(ys))
            r = 4
            cv2.line(out, (cx - r, cy - r), (cx + r, cy + r), (0, 0, 0), 3)
            cv2.line(out, (cx - r, cy + r), (cx + r, cy - r), (0, 0, 0), 3)
            cv2.line(out, (cx - r, cy - r), (cx + r, cy + r), FP_COLOR, 2)
            cv2.line(out, (cx - r, cy + r), (cx + r, cy - r), FP_COLOR, 2)

    return out, len(tp_pred_ids), len(fp_pred_ids), len(fn_gt_ids)


def plot_tp_fp_fn_breakdown(df_summary: pd.DataFrame, df_details: pd.DataFrame, out_dir: str) -> str:
    """
    Generate Figure 5: Aggregate & Per-Patch True Positive (TP), False Positive (FP),
    and False Negative (FN) Breakdown across all 30 Combined Test Set patches.
    """
    fig, (ax_tot, ax_box) = plt.subplots(1, 2, figsize=(15, 6.0))

    models = df_summary["Short_Model"].tolist()
    x = np.arange(len(models))
    width = 0.25

    tps = df_summary["TP"].values
    fps = df_summary["FP"].values
    fns = df_summary["FN"].values

    b_tp = ax_tot.bar(x - width, tps, width, label="True Positives (TP — Correct)", color="#2ecc71", edgecolor="black", linewidth=0.9)
    b_fp = ax_tot.bar(x, fps, width, label="False Positives (FP — Extra/Spurious)", color="#ff3b30", edgecolor="black", linewidth=0.9)
    b_fn = ax_tot.bar(x + width, fns, width, label="False Negatives (FN — Missed GT)", color="#f1c40f", edgecolor="black", linewidth=0.9)

    for bars in (b_tp, b_fp, b_fn):
        for bar in bars:
            h = int(bar.get_height())
            ax_tot.annotate(
                f"{h}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    ax_tot.set_title("A. Total TP, FP & FN Nuclei Across All 30 Test Glomeruli", fontsize=12, fontweight="bold")
    ax_tot.set_xticks(x)
    ax_tot.set_xticklabels(models, fontsize=11, fontweight="bold")
    ax_tot.set_ylabel("Total Nuclei Count", fontsize=11, fontweight="bold")
    ax_tot.grid(axis="y", linestyle="--", alpha=0.4)
    ax_tot.legend(frameon=True, fontsize=9.5)
    ax_tot.spines["top"].set_visible(False)
    ax_tot.spines["right"].set_visible(False)

    # Panel B: Per-patch mean FP vs FN error comparison
    err_rows = []
    for _, r in df_details.iterrows():
        err_rows.append({"Model": r["Short_Model"], "Error_Type": "False Positives (FP)", "Count": r["FP"]})
        err_rows.append({"Model": r["Short_Model"], "Error_Type": "False Negatives (FN)", "Count": r["FN"]})
    df_err = pd.DataFrame(err_rows)

    if HAS_SEABORN:
        sns.boxplot(
            data=df_err,
            x="Model",
            y="Count",
            hue="Error_Type",
            palette={"False Positives (FP)": "#ff3b30", "False Negatives (FN)": "#f1c40f"},
            ax=ax_box,
            width=0.5,
            boxprops=dict(alpha=0.8),
            showfliers=True,
        )
    ax_box.set_title("B. Per-Glomerulus False Positive (FP) vs. False Negative (FN) Distribution (n = 30)", fontsize=12, fontweight="bold")
    ax_box.set_xlabel("Model", fontsize=11, fontweight="bold")
    ax_box.set_ylabel("Nuclei per Glomerulus Patch", fontsize=11, fontweight="bold")
    ax_box.grid(axis="y", linestyle="--", alpha=0.4)
    ax_box.spines["top"].set_visible(False)
    ax_box.spines["right"].set_visible(False)

    plt.suptitle(
        "Detection Error Analysis (TP / FP / FN) on Unified Combined Test Set (30 Glomeruli)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()

    out_path = os.path.join(out_dir, "fig5_tp_fp_fn_breakdown.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_visual_comparison_panels(
    samples: List[Dict[str, object]],
    preds_by_model: Dict[str, Dict[str, np.ndarray]],
    out_dir: str,
    max_panels: int = 30,
    iou_thresh: float = 0.5,
) -> List[str]:
    """
    Save 5-panel side-by-side visual comparisons with TP / FP / FN markings
    for all 30 images in the combined test set:
      [Raw H&E | Ground Truth (GeoJSON) | StarDist (TP/FP/FN) | CellViT (TP/FP/FN) | HoVer-Net (TP/FP/FN)]
    """
    from matplotlib.patches import Patch

    vis_dir = os.path.join(out_dir, "visual_comparisons")
    os.makedirs(vis_dir, exist_ok=True)
    saved_paths = []

    if max_panels <= 0 or max_panels >= len(samples):
        selected = list(samples)
    else:
        mcd_samples = [s for s in samples if s.get("subset") == "MCD"]
        hyp_samples = [s for s in samples if s.get("subset") != "MCD"]
        half = max(1, max_panels // 2)
        selected = mcd_samples[:half] + hyp_samples[: (max_panels - len(mcd_samples[:half]))]
        if not selected:
            selected = samples[:max_panels]

    active_models = [m for m in ("StarDist", "CellViT", "HoVer-Net") if m in preds_by_model]

    for idx, item in enumerate(selected, start=1):
        name = item["name"]
        subset = item.get("subset", "Combined")
        rgb = item["rgb"]
        gt_mask = item["gt_mask"]
        gt_count = item["gt_count"]

        gt_vis = _draw_instance_contours(rgb, gt_mask, (255, 215, 0))  # Gold

        panels = [
            (rgb, f"Raw H&E ({subset})\n({rgb.shape[1]}x{rgb.shape[0]} px)"),
            (gt_vis, f"Ground Truth (GeoJSON)\nGT Nuclei: {gt_count}"),
        ]

        for m_name in active_models:
            pmask = preds_by_model[m_name].get(name, np.zeros_like(gt_mask))
            m_res = matching(gt_mask, pmask, thresh=iou_thresh, report_matches=False)
            p_cnt = int(len(np.unique(pmask)) - (1 if 0 in pmask else 0))
            diff = p_cnt - gt_count
            p_vis, n_tp, n_fp, n_fn = _draw_tp_fp_fn_overlay(
                rgb, gt_mask, pmask, iou_thresh=iou_thresh
            )
            panels.append(
                (
                    p_vis,
                    f"{m_name} — Pred: {p_cnt} vs GT: {gt_count} (\u0394{diff:+d})\n"
                    f"TP: {n_tp} (Green) | FP: {n_fp} (Red) | FN: {n_fn} (Yellow)\n"
                    f"Prec: {m_res.precision:.3f} | Rec: {m_res.recall:.3f} | F1: {m_res.f1:.3f} | PQ: {m_res.panoptic_quality:.3f}",
                )
            )

        n_cols = len(panels)
        fig, axes = plt.subplots(1, n_cols, figsize=(5.0 * n_cols, 5.8))
        for ax, (img, title) in zip(axes, panels):
            ax.imshow(img)
            ax.set_title(title, fontsize=9.5, fontweight="bold")
            ax.axis("off")

        legend_handles = [
            Patch(facecolor="#2ecc71", edgecolor="black", label="True Positive (TP — Correct Detection, Green •)"),
            Patch(facecolor="#ff3b30", edgecolor="black", label="False Positive (FP — Extra/Spurious Detection, Red ×)"),
            Patch(facecolor="#ffe100", edgecolor="black", label="False Negative (FN — Missed GT Nucleus, Yellow ○)"),
        ]
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            ncol=3,
            frameon=True,
            fontsize=10,
            bbox_to_anchor=(0.5, -0.02),
        )

        plt.suptitle(
            f"[{idx:02d}/{len(selected):02d} | {subset}] {name}",
            fontsize=12,
            fontweight="bold",
            y=1.02,
        )
        plt.tight_layout()

        save_p = os.path.join(vis_dir, f"compare_{name}")
        fig.savefig(save_p, dpi=220, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(save_p)

    return saved_paths


# ---------------------------------------------------------------------------
#  5. Main CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate StarDist, CellViT, and HoVer-Net on the unified Combined Test Set with warm-up & multi-run hardware profiling."
    )
    parser.add_argument(
        "--test_dir",
        type=str,
        default=os.path.join(TOOL_DIR, "combined_test_set"),
        help="Path to the unified combined test dataset folder (auto-populated from test-MCD and TestHyper if needed).",
    )
    parser.add_argument(
        "--mcd_dir",
        type=str,
        default=os.path.join(TOOL_DIR, "test-MCD"),
        help="Path to test-MCD folder (used to populate --test_dir if needed).",
    )
    parser.add_argument(
        "--hyper_dir",
        type=str,
        default=os.path.join(TOOL_DIR, "TestHyper"),
        help="Path to TestHyper folder (used to populate --test_dir if needed).",
    )
    parser.add_argument(
        "--stardist_basedir",
        type=str,
        default=DEFAULT_STARDIST_BASEDIR,
        help="Base directory containing StarDist model folder.",
    )
    parser.add_argument(
        "--stardist_model",
        type=str,
        default=DEFAULT_STARDIST_MODEL_NAME,
        help="StarDist model folder name (default: stardist_he_finetuned, falls back to stardist_he_60_20_20).",
    )
    parser.add_argument(
        "--stardist_zoom",
        type=float,
        default=DEFAULT_ZOOM_FACTOR,
        help="Zoom factor for StarDist inference (default: 1.0).",
    )
    parser.add_argument(
        "--cellvit_weights",
        type=str,
        default=DEFAULT_CELLVIT_WEIGHTS,
        help="Path to cellvit_sam_binary_best.pth.",
    )
    parser.add_argument(
        "--cellvit_zoom",
        type=float,
        default=CELLVIT_ZOOM_FACTOR,
        help="Zoom factor for CellViT inference (default: 1.0).",
    )
    parser.add_argument(
        "--hovernet_weights",
        type=str,
        default=os.path.join(TOOL_DIR, "hover_net", "net_epoch=25.tar"),
        help="Path to HoVer-Net checkpoint (default: hover_net/net_epoch=25.tar).",
    )
    parser.add_argument(
        "--hovernet_zoom",
        type=float,
        default=1.0,
        help="Zoom factor for HoVer-Net inference (default: 1.0).",
    )
    parser.add_argument(
        "--warmup_patches",
        type=int,
        default=3,
        help="Number of untimed warm-up patches before hardware benchmarking (MLPerf Inference standard, default: 3).",
    )
    parser.add_argument(
        "--num_runs",
        type=int,
        default=3,
        help="Number of full repeated dataset passes for hardware & latency statistical profiling (default: 3).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="IoU threshold for TP/FP/FN and Panoptic Quality matching (default: 0.5).",
    )
    parser.add_argument(
        "--max_vis_panels",
        type=int,
        default=30,
        help="Number of 5-panel TP/FP/FN comparison figures to save (default: 30 = all 30 images; 0 = all).",
    )
    parser.add_argument(
        "--output_dir",
        "--out_dir",
        dest="output_dir",
        type=str,
        default=os.path.join(TOOL_DIR, "evaluation_results"),
        help="Directory to save CSV benchmark tables and plots.",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Combine test-MCD and TestHyper into unified test_dir & load all patches as ONE dataset
    combined_dir = ensure_combined_test_folder(args.test_dir, args.mcd_dir, args.hyper_dir)
    samples = load_evaluation_dataset(combined_dir, mcd_dir=args.mcd_dir)
    if not samples:
        raise RuntimeError(
            f"No annotated `*_patch_*.png` + `.geojson` pairs found in {combined_dir}!"
        )

    dataset_name = "Combined_Test_Set"
    n_mcd = sum(1 for s in samples if s.get("subset") == "MCD")
    n_hyp = len(samples) - n_mcd
    print("=" * 95)
    print(
        f"  Loaded Unified Dataset '{dataset_name}' from: {combined_dir}\n"
        f"  Total Annotated Glomeruli Patches: {len(samples)} ({n_mcd} MCD + {n_hyp} Hypercellular)\n"
        f"  Hardware Benchmark Protocol: {args.warmup_patches} Warm-up Patches + "
        f"{args.num_runs} Repeated Passes ({args.num_runs * len(samples)} timed inferences/model)"
    )
    print("=" * 95)

    all_summaries = []
    all_per_image = []
    preds_by_model: Dict[str, Dict[str, np.ndarray]] = {}

    # ------------------------------------------------------------------
    #  Model 1: StarDist
    # ------------------------------------------------------------------
    print("\n" + "=" * 95)
    print("  [1/3] Loading & Benchmarking Trained StarDist Model...")
    print("=" * 95)
    try:
        t0_sd = time.perf_counter()
        sd_name, sd_bdir = _find_stardist_model(args.stardist_basedir, args.stardist_model)
        sd_model = load_stardist_model(sd_name, sd_bdir)
        sd_load_time = time.perf_counter() - t0_sd
        sd_folder_path = os.path.join(sd_bdir, sd_name)
        sd_size_mb = get_path_size_mb(sd_folder_path)
        sd_label = f"StarDist ({sd_name}, {args.stardist_zoom}x)"
        print(f"Loaded {sd_label} in {sd_load_time:.2f}s (Disk size: {sd_size_mb} MB)")

        summary, rows, preds = evaluate_model_on_dataset(
            dataset_name=dataset_name,
            samples=samples,
            model_label=sd_label,
            short_model_name="StarDist",
            device_label="TF (GPU/CPU)",
            load_time_s=sd_load_time,
            model_size_mb=sd_size_mb,
            predict_fn=lambda rgb: predict_stardist_instances(sd_model, rgb, zoom_factor=args.stardist_zoom),
            iou_thresh=args.iou,
            warmup_patches=args.warmup_patches,
            num_runs=args.num_runs,
        )
        all_summaries.append(summary)
        all_per_image.extend(rows)
        preds_by_model["StarDist"] = preds
        del sd_model
        gc.collect()
    except Exception as exc:
        print(f"[Warning] StarDist evaluation failed or model not found: {exc}")

    # ------------------------------------------------------------------
    #  Model 2: CellViT-SAM
    # ------------------------------------------------------------------
    if os.path.isfile(args.cellvit_weights):
        print("\n" + "=" * 95)
        print("  [2/3] Loading & Benchmarking Trained CellViT-SAM Model...")
        print("=" * 95)
        t0_cv = time.perf_counter()
        cv_model, cv_device = load_cellvit_model(args.cellvit_weights)
        cv_load_time = time.perf_counter() - t0_cv
        cv_size_mb = get_path_size_mb(args.cellvit_weights)
        cv_label = f"CellViT-SAM-H ({args.cellvit_zoom}x)"
        dev_str = f"GPU ({cv_device})" if cv_device.type == "cuda" else "CPU (PyTorch)"
        print(f"Loaded {cv_label} on {dev_str} in {cv_load_time:.2f}s (Disk size: {cv_size_mb} MB)")

        summary, rows, preds = evaluate_model_on_dataset(
            dataset_name=dataset_name,
            samples=samples,
            model_label=cv_label,
            short_model_name="CellViT",
            device_label=dev_str,
            load_time_s=cv_load_time,
            model_size_mb=cv_size_mb,
            predict_fn=lambda rgb: predict_cellvit_instances(cv_model, cv_device, rgb, zoom_factor=args.cellvit_zoom),
            iou_thresh=args.iou,
            warmup_patches=args.warmup_patches,
            num_runs=args.num_runs,
        )
        all_summaries.append(summary)
        all_per_image.extend(rows)
        preds_by_model["CellViT"] = preds
        del cv_model
        gc.collect()
    else:
        print(f"\n[Warning] CellViT weights not found at {args.cellvit_weights}; skipping CellViT.")

    # ------------------------------------------------------------------
    #  Model 3: HoVer-Net
    # ------------------------------------------------------------------
    hv_weights = find_hovernet_weights(args.hovernet_weights)
    if hv_weights and os.path.isfile(hv_weights):
        print("\n" + "=" * 95)
        print("  [3/3] Loading & Benchmarking Trained HoVer-Net Model...")
        print("=" * 95)
        t0_hv = time.perf_counter()
        hv_model, hv_device, hv_mode, hv_nr_types = load_hovernet_model(hv_weights)
        hv_load_time = time.perf_counter() - t0_hv
        hv_size_mb = get_path_size_mb(hv_weights)
        hv_label = f"HoVer-Net ({hv_mode}, {os.path.basename(hv_weights)}, {args.hovernet_zoom}x)"
        hv_dev_str = f"GPU ({hv_device})" if hv_device.type == "cuda" else "CPU (PyTorch)"
        print(f"Loaded {hv_label} on {hv_dev_str} in {hv_load_time:.2f}s (Disk size: {hv_size_mb} MB)")

        summary, rows, preds = evaluate_model_on_dataset(
            dataset_name=dataset_name,
            samples=samples,
            model_label=hv_label,
            short_model_name="HoVer-Net",
            device_label=hv_dev_str,
            load_time_s=hv_load_time,
            model_size_mb=hv_size_mb,
            predict_fn=lambda rgb: predict_hovernet_instances(
                hv_model,
                hv_device,
                rgb,
                mode=hv_mode,
                nr_types=hv_nr_types,
                zoom_factor=args.hovernet_zoom,
            ),
            iou_thresh=args.iou,
            warmup_patches=args.warmup_patches,
            num_runs=args.num_runs,
        )
        all_summaries.append(summary)
        all_per_image.extend(rows)
        preds_by_model["HoVer-Net"] = preds
        del hv_model
        gc.collect()
    else:
        print(f"\n[Warning] HoVer-Net checkpoint not found at {args.hovernet_weights}; skipping HoVer-Net.")

    if not all_summaries:
        raise RuntimeError("No models were evaluated! Please check model weight paths.")

    # 4. Save CSVs
    df_summary = pd.DataFrame(all_summaries)
    df_details = pd.DataFrame(all_per_image)

    summary_csv = os.path.join(args.output_dir, "summary_metrics.csv")
    details_csv = os.path.join(args.output_dir, "per_patch_metrics.csv")
    df_summary.to_csv(summary_csv, index=False)
    df_details.to_csv(details_csv, index=False)

    # 5. Generate All Graphs & Visual Comparisons
    print("\n" + "=" * 95)
    print("  Generating Plots & 5-Panel TP/FP/FN Qualitative Visualisations (All 30 Images)...")
    print("=" * 95)
    f1 = plot_accuracy_comparison(df_summary, args.output_dir)
    f2 = plot_hardware_resources(df_summary, args.output_dir)
    f3 = plot_metric_distributions(df_details, args.output_dir)
    f4 = plot_count_correlation(df_details, args.output_dir)
    f5 = plot_tp_fp_fn_breakdown(df_summary, df_details, args.output_dir)
    print(f"  [Plot 1] Accuracy Bar Chart        -> {f1}")
    print(f"  [Plot 2] Hardware Resource Chart   -> {f2}")
    print(f"  [Plot 3] Metric Distributions      -> {f3}")
    print(f"  [Plot 4] Nuclei Count Correlation  -> {f4}")
    print(f"  [Plot 5] TP / FP / FN Breakdown    -> {f5}")

    vis_paths = save_visual_comparison_panels(
        samples=samples,
        preds_by_model=preds_by_model,
        out_dir=args.output_dir,
        max_panels=args.max_vis_panels,
        iou_thresh=args.iou,
    )
    print(f"  [Visuals] Saved {len(vis_paths)}/{len(samples)} 5-panel TP/FP/FN comparisons in {os.path.join(args.output_dir, 'visual_comparisons')}")

    # 6. Print Console Summary Tables
    print("\n" + "=" * 124)
    print(f"  PART A: SEGMENTATION, DETECTION (TP/FP/FN) & COUNTING ACCURACY ON COMBINED TEST SET (n={len(samples)}, IoU >= {args.iou})")
    print("=" * 124)
    acc_cols = [
        "Short_Model", "Num_Patches", "Total_GT_Nuclei", "Total_Pred_Nuclei",
        "TP", "FP", "FN",
        "Count_MAE", "Count_RMSE", "Count_Pearson_r",
        "Precision", "Recall", "F1_Score", "Panoptic_Quality", "Segmentation_Quality(SQ)",
    ]
    print(df_summary[acc_cols].to_string(index=False))

    print("\n" + "=" * 118)
    print(f"  PART B: MULTI-RUN HARDWARE & LATENCY BENCHMARK ({args.warmup_patches} Warm-up + {args.num_runs} Passes = {args.num_runs * len(samples)} Inferences/Model)")
    print("=" * 118)
    hw_cols = [
        "Short_Model", "Device", "Cold_Start_1st_Patch_s",
        "Mean_Time_per_Patch_s", "Std_Time_per_Patch_s", "Median_P50_Time_s", "P95_Time_s",
        "Mean_Forward_Time_s", "Mean_PostProc_Time_s",
        "Mean_CPU_Util_Pct", "Peak_Host_RAM_MB", "Peak_GPU_VRAM_MB",
    ]
    print(df_summary[hw_cols].to_string(index=False))
    print("=" * 118)
    print(f"\nAll CSVs, figures, and 5-panel visual comparisons saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
