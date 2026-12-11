# Gigapixel Multi-Model Vision Pipeline (SegFormer + CellViT + StarDist)

An end-to-end computer vision system for **gigapixel image segmentation, instance detection, and multi-model hardware benchmarking**, built with PyTorch, TensorFlow, OpenSlide, OpenCV, and Streamlit.

The pipeline processes $100{,}000 \times 100{,}000+$ pixel TIFF images without exhausting GPU/host memory—combining sliding-window Vision Transformer segmentation  connected-component region of interest extraction, and a dual-backend (GPU/CPU) Nuclei/ Cell Counting Models. This pipeline is presented through an Interactive User Interface, with doctor friendly features like High Resolution Slide Viewing, Inference and Medical Reports Graph Generation with final report consolidation. 

---

## System Architecture

```text
Gigapixel Pyramidal TIFF / OME-TIFF
   │
   ├── 1. Ingestion & Metadata (core/file_io.py)
   │      • OpenSlide / TiffFile / OpenCV reader +  TIFF IFD scale parser
   │      • Automated chromatic segmentation & morphological clustering for multi-region slides
   │
   ├── 2. Stage 1 — Macro Semantic Segmentation (core/segmentation.py)
   │      • SegFormer-B0 (PyTorch / CUDA) over 512×512 overlapping tiles
   │      • Background tile screening + 2D Gaussian probability stitching
   │
   ├── 3. Stage 2 — ROI Extraction (core/glomeruli_extraction.py)
   │      • Connected-components contour filtering (area, solidity, aspect ratio, confidence)
   │      • Native-resolution Region of Interest cropping & physical area scaling
   │
   ├── 4. Stage 3 — Dense Instance Segmentation (core/cellvit_detection.py, core/nuclei_detection.py)
   │      • Option A (GPU): CellViT-SAM-H (ViT backbone + tiled inference + watershed splitting)
   │      • Option B (CPU): StarDist-2D (32-ray star-convex polygon regression + NMS)
   │      • Option C: Side-by-Side Comparison with live latency, RAM & VRAM statistics
   │
   └── 5. Stage 4 — Visualization & Export (core/visualization.py, app.py)
          • Interactive Canvas viewer, 3-panel visual audits, distribution plots & CSV/JSON exports
```

---

## Application Walkthrough & UI Previews

### Phase 1 — Interactive Gigapixel Slide Viewer & Segmentation Overlay
Multi-resolution HTML5 Canvas viewer supporting smooth drag-to-pan, cursor-anchored wheel zoom (up to $60\times$), a top-right mini-map navigator, quick-jump ROI pills, and toggleable polygon contours and instance centroids.

![Phase 1 — Interactive Whole-Slide Viewer with Region Overlays](assets/phase1_viewer_a.png)

![Phase 1 — 60x Zoomed ROI Inspection with Instance Centroids](assets/phase1_viewer_b.png)

### Phase 2 — Extracted ROI Gallery
Displays all segmented regions of interest cropped at native resolution in a multi-column grid, labeled with unique IDs and physically calibrated surface areas ($\mu\text{m}^2$).

![Phase 2 — Extracted ROI Gallery](assets/phase2_gallery.png)

### Phase 3 — Dual-Model Instance Profiling & 3-Panel Visual Audit
Executes **CellViT-SAM-H** (GPU), **StarDist-2D** (CPU), or **Side-by-Side Comparison** with live hardware telemetry (model load time, latency, throughput, RAM, and peak VRAM) alongside a synchronized 3-panel visual audit (Raw Crop | Segmented Boundary | Counted Centroids).

![Phase 3 — Hardware Telemetry and 3-Panel Visual Audit](assets/phase3_nuclei_3panel.png)

---

## Multi-Model Benchmarking Harness

The repository includes an automated evaluation harness (`evaluate_test_sets.py`) comparing **StarDist-2D** (lightweight CPU CNN), **CellViT-SAM-H** (GPU Vision Transformer), and **HoVer-Net** (GPU multi-branch CNN) using multi-run warm-up and stage-decomposed profiling (forward pass vs. CPU post-processing, peak VRAM, and host RSS RAM).

> *Quantitative accuracy metrics, hardware benchmark tables, and statistical distribution figures are withheld pending paper publication.*

---

## Repository Structure

```text
├── app.py                                  # Streamlit UI shell & 60 FPS HTML5 Canvas viewer
├── core/
│   ├── config.py                           # Centralized thresholds, model paths & tiling config
│   ├── data_models.py                      # Typed dataclasses for inter-stage pipeline state
│   ├── file_io.py                          # OpenSlide/TiffFile/OpenCV I/O, binary BigTIFF MPP parser & ROI clustering
│   ├── segmentation.py                     # SegFormer-B0 tiled inference & Gaussian probability stitching
│   ├── glomeruli_extraction.py             # Contour filtering, physical scaling & ROI cropping
│   ├── cellvit_detection.py                # CellViT-SAM-H tiled GPU inference & watershed post-processing
│   ├── nuclei_detection.py                 # StarDist-2D CPU-isolated inference & polygon NMS
│   └── visualization.py                    # 3-panel visual audit renderer
├── evaluate_test_sets.py                   # Multi-run MLPerf/SC'15 hardware & accuracy benchmarking harness
├── requirements.txt                        # Core Python dependencies
├── requirements_onnx.txt                   # Lightweight ONNX Runtime dependencies
└── assets/                                 # Benchmark charts & visual evaluation figures
```

---

## Requirements & Stage-by-Stage Dependency Map

All dependencies are pinned in [`requirements.txt`](requirements.txt) (full PyTorch + TensorFlow + Streamlit stack) and [`requirements_onnx.txt`](requirements_onnx.txt) (lightweight ONNX-only inference).

### System Prerequisites
- **Python:** 3.8+
- **GPU (Recommended for SegFormer & CellViT-SAM-H):** NVIDIA CUDA-capable GPU (tested on NVIDIA A100 40 GB / 80 GB; StarDist-2D runs on CPU with 0 MB VRAM)
- **System Libraries:** `libopenslide0` (for native OpenSlide pyramidal TIFF/SVS reading)

### Which Stage Needs What

| Pipeline Stage | Module(s) | Required Packages | Purpose |
| :--- | :--- | :--- | :--- |
| **0. WSI I/O, Metadata & Region Clustering** | `core/file_io.py` | `tifffile>=2023.1.0`, `imagecodecs>=2022.9.26`, `openslide-python>=1.4.0`, `opencv-python-headless>=4.5.0`, `Pillow>=9.0.0`, `numpy>=1.22.0,<1.25.0`, `scipy>=1.7.0` | Multi-tier pyramidal TIFF/SVS loading, OME-XML & binary BigTIFF IFD scale extraction, and chromatic tissue/specimen clustering |
| **1. Macro Semantic Segmentation** | `core/segmentation.py` | `torch>=1.13.0`, `torchvision>=0.14.0`, `transformers>=4.30.0,<5.0.0`, `segmentation_models_pytorch>=0.3.3,<0.4`, `opencv-python-headless`, `scipy` | SegFormer-B0 tiled GPU inference, background tile skipping, 2D Gaussian blending, and morphological mask cleanup |
| **2. ROI Extraction** | `core/glomeruli_extraction.py` | `opencv-python-headless`, `scipy`, `numpy` | Connected-components contour filtering (area, solidity, aspect ratio, confidence) and native-res cropping |
| **3A. Dense Instance Segmentation (GPU — CellViT)** | `core/cellvit_detection.py` | `torch>=1.13.0`, `timm>=0.6.12`, `einops>=0.6.0`, `scikit-image>=0.19.0`, `scipy`, `psutil>=5.9.0` (+ cloned `CellViT` repo) | CellViT-SAM-H tiled GPU inference, distance-transform watershed splitting, point-in-mask filtering, and VRAM/RAM telemetry |
| **3B. Dense Instance Segmentation (CPU — StarDist)** | `core/nuclei_detection.py` | `tensorflow>=2.12.0,<2.13`, `stardist>=0.8.3,<1.0`, `csbdeep>=0.7.4,<1.0`, `h5py>=3.7.0`, `numba>=0.56.0`, `llvmlite>=0.39.0`, `psutil` | CPU-isolated StarDist-2D star-convex polygon regression, percentile normalization, and Numba-accelerated polygon NMS |
| **4. Interactive UI, Charts & Exports** | `app.py`, `core/visualization.py` | `streamlit>=1.28.0,<2.0`, `matplotlib>=3.5.0`, `seaborn>=0.12.0,<1.0`, `pandas>=1.4.0`, `reportlab>=3.5.0,<5.0`, `tqdm>=4.64.0` | Streamlit web dashboard, 60 FPS HTML5 Canvas viewer, 3-panel visual audits, distribution plots, and CSV/PDF exports |
| **5. Multi-Model Benchmarking** | `evaluate_test_sets.py` | `torch`, `tensorflow`, `stardist`, `scikit-image`, `psutil`, `matplotlib`, `seaborn`, `pandas` | 3-pass MLPerf/SC'15 accuracy (F1/PQ/SQ/MAE) and hardware (VRAM/RAM/latency) benchmarking harness |

---

## Quickstart

> **Note:** Model checkpoints (`.pth`, `.h5`, `.onnx`) and gigapixel `.tiff` datasets are excluded from Git via `.gitignore` due to size and data-privacy constraints.

### 1. Clone & Install Dependencies
```bash
git clone <your-repo-url>
cd <repo-folder>
pip install -r requirements.txt

# Clone CellViT model architecture (required for CellViT-SAM-H inference)
git clone https://github.com/TIO-IKIM/CellViT.git
```

### 2. Place Model Weights
Place your trained checkpoints in the project root (or configure custom paths in the sidebar):
- `best_segformer.pth` (SegFormer-B0 weights)
- `cellvit_sam_binary_best.pth` (Fine-tuned CellViT-SAM-H weights)
- `stardist_he_finetuned/` (Fine-tuned StarDist-2D model folder)

### 3. Launch the Application
```bash
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

### 4. Run via Docker (GPU-Accelerated)
```bash
docker run -it --rm --gpus '"device=0"' --shm-size=16g -p 8501:8501 \
  -v $(pwd):/workspace -w /workspace <your-docker-image> \
  streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
```

---

## Tech Stack
- **Deep Learning & Inference:** PyTorch, TensorFlow/Keras, Hugging Face Transformers (SegFormer), CellViT (SAM-H), StarDist-2D, HoVer-Net, ONNX Runtime
- **Computer Vision & Gigapixel I/O:** OpenSlide, `tifffile`, OpenCV, scikit-image, SciPy, NumPy, Pillow
- **Frontend & Visualization:** Streamlit, HTML5 Canvas (custom JS pan/zoom viewer), Matplotlib, Pandas
- **Deployment & Profiling:** Docker (NVIDIA CUDA), `psutil`, PyTorch CUDA memory profiler
