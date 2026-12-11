"""
core/visualization.py
=====================
Matplotlib/Seaborn figure generation.

  - 3-panel glomerulus figures  (Raw | Boundary+Area | Nuclei as yellow dots)
  - KDE distribution bell curves  (Cellularity Density, Glomerular Area)
"""
from __future__ import annotations

import io
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import (
    OVERLAY_CONTOUR_RGB,
    OVERLAY_DEFAULT_ALPHA,
    OVERLAY_FILL_RGB,
    OVERLAY_MAX_PREVIEW_PX,
    THEME,
)
from .data_models import GlomerulusData


# ---------------------------------------------------------------------------
#  WSI Mask Overlay (Tab 1)
# ---------------------------------------------------------------------------

def make_mask_overlay(
    slide_rgb: np.ndarray,
    mask: np.ndarray,
    alpha: float = OVERLAY_DEFAULT_ALPHA,
    fill_rgb: Tuple[int, int, int] = OVERLAY_FILL_RGB,
    contour_rgb: Tuple[int, int, int] = OVERLAY_CONTOUR_RGB,
    draw_contours: bool = True,
    max_px: int = OVERLAY_MAX_PREVIEW_PX,
) -> np.ndarray:
    """
    Blend the glomerulus mask on top of the slide preview.

    slide_rgb : (h, w, 3) uint8 — usually the WSI thumbnail
    mask      : (H, W) uint8 0/255 — any size; it is resized to the preview
    alpha     : transparency of the coloured fill (0 = invisible, 1 = solid)
    """
    import cv2

    preview = slide_rgb
    h, w = preview.shape[:2]

    # Keep the preview a reasonable size for the browser
    scale = min(1.0, float(max_px) / max(h, w))
    if scale < 1.0:
        preview = cv2.resize(preview, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_AREA)
        h, w = preview.shape[:2]

    step = max(1, min(mask.shape[0] // (2 * h), mask.shape[1] // (2 * w)))
    mask_sub = np.ascontiguousarray(mask[::step, ::step])

    mask_small = cv2.resize(mask_sub, (w, h), interpolation=cv2.INTER_AREA)
    inside = mask_small > 127

    out = preview.copy()
    colour = np.array(fill_rgb, dtype=np.float32)
    out[inside] = ((1.0 - alpha) * preview[inside].astype(np.float32)
                   + alpha * colour).astype(np.uint8)

    if draw_contours:
        contours, _ = cv2.findContours(inside.astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        thickness = max(1, int(round(max(h, w) / 800)))
        cv2.drawContours(out, contours, -1, tuple(int(c) for c in contour_rgb),
                         thickness)
    return out


def _instance_edges(labels: np.ndarray) -> np.ndarray:
    """1 where a pixel's neighbour has a different instance id (nucleus border)."""
    edges = np.zeros(labels.shape, dtype=np.uint8)
    edges[:-1, :] |= (labels[:-1, :] != labels[1:, :])
    edges[:, :-1] |= (labels[:, :-1] != labels[:, 1:])
    return edges


def _safe_area_um2(g: GlomerulusData) -> float:
    """Safely extract glomerular area in µm² regardless of dataclass version."""
    val = getattr(g, "area_um2", None)
    if val is None:
        val = getattr(g, "area", None)
    if val is None or float(val) <= 0.0:
        px = getattr(g, "pixel_count", 0) or 0
        if px <= 0 and getattr(g, "crop_mask", None) is not None:
            px = int(np.sum(g.crop_mask > 0))
        val = float(px) * (0.65 ** 2)
    return float(val)


# ---------------------------------------------------------------------------
#  3-Panel Visualisation (Direct Notebook Mirror)
# ---------------------------------------------------------------------------

def make_3panel_figure(g: GlomerulusData) -> plt.Figure:
    """
    Three-panel notebook visualisation:
      Panel 1 : Raw H&E crop
      Panel 2 : Boundary contour overlay  + area label
      Panel 3 : Masked nuclei centres as yellow dots + count/density
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor=THEME["bg"])

    for ax in axes:
        ax.set_facecolor(THEME["bg"])
        ax.tick_params(colors=THEME["text"], labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(THEME["border"])

    area_um2 = _safe_area_um2(g)
    has_contour = (
        g.crop_mask is not None
        and np.any(g.crop_mask > 0)
        and not np.all(g.crop_mask > 0)
    )

    # Panel 1 — Raw H&E
    axes[0].imshow(g.crop_rgb)
    axes[0].set_title(
        "Glom {} \u2014 Raw".format(g.gid),
        color=THEME["text"], fontsize=12, fontweight="bold",
    )
    axes[0].axis("off")

    # Panel 2 — Boundary + Area
    axes[1].imshow(g.crop_rgb)
    if has_contour:
        axes[1].contour(g.crop_mask, levels=[0.5], colors="red", linewidths=2)
    axes[1].set_title(
        "Area: {:.0f} \u00b5m\u00b2".format(area_um2),
        color=THEME["text"], fontsize=12, fontweight="bold",
    )
    axes[1].axis("off")

    # Panel 3 — Detected nuclei (outlines if available, plus centre dots)
    axes[2].imshow(g.crop_rgb)
    if has_contour:
        axes[2].contour(g.crop_mask, levels=[0.5], colors="red", linewidths=1)
    if g.nuclei_labels is not None and g.nuclei_labels.max() > 0:
        edges = _instance_edges(g.nuclei_labels)
        if np.any(edges > 0) and not np.all(edges > 0):
            axes[2].contour(edges, levels=[0.5], colors="cyan", linewidths=0.6)
    if g.valid_nuc_x:
        axes[2].scatter(
            g.valid_nuc_x,
            g.valid_nuc_y,
            color="yellow",
            s=10 if g.nuclei_labels is not None else 18,
            edgecolors="black",
            linewidths=0.5,
            zorder=5,
        )
    model_tag = "{} | ".format(g.nuclei_model) if getattr(g, "nuclei_model", "") else ""
    axes[2].set_title(
        "{}Count: {} | Density: {:.1f}".format(
            model_tag, g.nuclei_count, g.cellularity_density
        ),
        color=THEME["text"], fontsize=12, fontweight="bold",
    )
    axes[2].axis("off")

    plt.tight_layout(pad=1.2)
    return fig


def make_3panel_figure_bytes(g: GlomerulusData) -> bytes:
    """Render the 3-panel figure to PNG bytes for display and PDF embedding."""
    fig = make_3panel_figure(g)
    buf = io.BytesIO()
    fig.savefig(
        buf, format="png", dpi=140,
        bbox_inches="tight", facecolor=THEME["bg"],
    )
    plt.close(fig)
    buf.seek(0)
    data = buf.getvalue()
    buf.close()
    return data


# ---------------------------------------------------------------------------
#  Distribution Plots (Seaborn KDE Bell Curves)
# ---------------------------------------------------------------------------

def plot_distributions(df: pd.DataFrame) -> Tuple[plt.Figure, plt.Figure]:
    """
    Two Seaborn histplots with KDE:
      1. Cellularity Density distribution (supports single-model `Cellularity_Density`
         OR multi-model `StarDist_Density` + `CellViT_Density`)
      2. Glomerular Area (`Area_um2`) distribution
    """
    # 1. Cellularity Density
    fig_dens, ax_dens = plt.subplots(figsize=(8, 4.5), facecolor=THEME["surface"])
    ax_dens.set_facecolor(THEME["surface"])

    plotted_density = False
    if "StarDist_Density" in df.columns or "CellViT_Density" in df.columns:
        for col_name, label, color in [
            ("StarDist_Density", "StarDist", "#3ecf8e"),
            ("CellViT_Density", "CellViT", "#5dade2"),
        ]:
            if col_name in df.columns:
                s_val = pd.to_numeric(df[col_name], errors="coerce").dropna()
                if len(s_val) > 0:
                    use_kde = len(s_val) >= 2 and s_val.nunique() >= 2
                    sns.histplot(
                        x=s_val,
                        bins=min(20, max(5, len(s_val))),
                        kde=use_kde,
                        color=color,
                        edgecolor="black",
                        alpha=0.55,
                        label=label,
                        ax=ax_dens,
                    )
                    plotted_density = True
        if plotted_density:
            ax_dens.legend(facecolor=THEME["surface"], edgecolor=THEME["border"], labelcolor=THEME["text"])

    if not plotted_density and "Cellularity_Density" in df.columns:
        s_dens = pd.to_numeric(df["Cellularity_Density"], errors="coerce").dropna()
        if len(s_dens) > 0:
            use_kde = len(s_dens) >= 2 and s_dens.nunique() >= 2
            sns.histplot(
                x=s_dens,
                bins=min(20, max(5, len(s_dens))),
                kde=use_kde,
                color="skyblue",
                edgecolor="black",
                ax=ax_dens,
            )

    ax_dens.set_title(
        "Cellularity Density Distribution",
        color=THEME["text"], fontsize=12, fontweight="bold",
    )
    ax_dens.set_xlabel(
        "Cellularity Density (nuclei / 1000 \u00b5m\u00b2)",
        color=THEME["text"], fontsize=10,
    )
    ax_dens.set_ylabel("Count", color=THEME["text"], fontsize=10)
    ax_dens.tick_params(colors=THEME["text"])
    for spine in ax_dens.spines.values():
        spine.set_color(THEME["border"])
    plt.tight_layout()

    # 2. Glomerular Area
    fig_area, ax_area = plt.subplots(figsize=(8, 4.5), facecolor=THEME["surface"])
    ax_area.set_facecolor(THEME["surface"])

    area_col = "Area_um2" if "Area_um2" in df.columns else ("area_um2" if "area_um2" in df.columns else None)
    if area_col is not None:
        s_area = pd.to_numeric(df[area_col], errors="coerce").dropna()
        if len(s_area) > 0:
            use_kde_area = len(s_area) >= 2 and s_area.nunique() >= 2
            sns.histplot(
                x=s_area,
                bins=min(20, max(5, len(s_area))),
                kde=use_kde_area,
                color="lightgreen",
                edgecolor="black",
                ax=ax_area,
            )

    ax_area.set_title(
        "Glomerular Area Distribution",
        color=THEME["text"], fontsize=12, fontweight="bold",
    )
    ax_area.set_xlabel(
        "Area (\u00b5m\u00b2)", color=THEME["text"], fontsize=10,
    )
    ax_area.set_ylabel("Count", color=THEME["text"], fontsize=10)
    ax_area.tick_params(colors=THEME["text"])
    for spine in ax_area.spines.values():
        spine.set_color(THEME["border"])
    plt.tight_layout()

    return fig_dens, fig_area
