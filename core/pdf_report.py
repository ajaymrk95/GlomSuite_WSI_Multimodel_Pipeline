"""
core/pdf_report.py
==================
ReportLab-based PDF generators.

  - Slide Summary PDF  : metadata, distributions, data table
  - Glomerulus Audit PDF: per-glom cards with 3-panel figures
"""
from __future__ import annotations

import gc
import io
import os
from typing import List

import numpy as np
import matplotlib.pyplot as plt

from .config import THEME
from .data_models import GlomerulusData, SlideContainer
from .visualization import plot_distributions

import pandas as pd


class PDFReportGenerator:
    """Generates slide-level and glomerulus-level audit PDF documents."""

    def __init__(
        self,
        slide_path: str,
        mpp: float,
        width: int,
        height: int,
        glomeruli: List[GlomerulusData],
    ):
        self.slide_path = slide_path
        self.mpp = mpp
        self.width = width
        self.height = height
        self.glomeruli = glomeruli

    # ------------------------------------------------------------------
    #  Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _fig_to_rl_image(fig, width_inches: float = 6.5):
        from reportlab.lib.units import inch
        from reportlab.platypus import Image as RLImage
        from PIL import Image as PILImage

        buf = io.BytesIO()
        fig.savefig(
            buf, format="png", dpi=140,
            bbox_inches="tight", facecolor="#ffffff",
        )
        plt.close(fig)
        buf.seek(0)
        pil = PILImage.open(buf)
        w_px, h_px = pil.size
        aspect = h_px / w_px
        buf.seek(0)
        return RLImage(buf, width=width_inches * inch,
                       height=width_inches * aspect * inch)

    @staticmethod
    def _bytes_to_rl_image(img_bytes: bytes, width_inches: float = 6.5):
        from reportlab.lib.units import inch
        from reportlab.platypus import Image as RLImage
        from PIL import Image as PILImage

        buf = io.BytesIO(img_bytes)
        pil = PILImage.open(buf)
        w_px, h_px = pil.size
        aspect = h_px / w_px
        buf.seek(0)
        return RLImage(buf, width=width_inches * inch,
                       height=width_inches * aspect * inch)

    # ------------------------------------------------------------------
    #  Slide Summary PDF
    # ------------------------------------------------------------------

    def generate_slide_summary_pdf(self) -> bytes:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.units import inch
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table,
            TableStyle, PageBreak,
        )

        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf, pagesize=letter,
            topMargin=0.5 * inch, bottomMargin=0.5 * inch,
            leftMargin=0.6 * inch, rightMargin=0.6 * inch,
        )
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "Title", parent=styles["Title"],
            fontSize=16, leading=20,
            textColor=colors.HexColor("#1a1a1a"),
        )
        heading_style = ParagraphStyle(
            "Heading", parent=styles["Heading2"],
            fontSize=12, leading=16,
            textColor=colors.HexColor("#2e2e2e"),
        )

        elements = []
        elements.append(Paragraph(
            "Glomerular Morphometry &amp; Nuclear Profiling &mdash; Summary",
            title_style,
        ))
        elements.append(Spacer(1, 10))

        areas = [g.area_um2 for g in self.glomeruli]
        densities = [g.cellularity_density for g in self.glomeruli]
        nuclei = [g.nuclei_count for g in self.glomeruli]

        meta = [
            ["Slide Image", os.path.basename(self.slide_path)],
            ["Dimensions", "{} x {} px".format(self.width, self.height)],
            ["Physical Resolution",
             "{:.4f} \u00b5m/px".format(self.mpp)],
            ["Total Glomeruli", str(len(self.glomeruli))],
            ["Mean Glomerular Area",
             "{:.1f} \u00b5m\u00b2".format(np.mean(areas)) if areas else "N/A"],
            ["Mean Nuclei per Glom",
             "{:.1f}".format(np.mean(nuclei)) if nuclei else "N/A"],
            ["Mean Cellularity Density",
             "{:.2f} / 1000 \u00b5m\u00b2".format(np.mean(densities))
             if densities else "N/A"],
        ]
        t = Table(meta, colWidths=[2.5 * inch, 4.0 * inch])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f4f4f5")),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#27272a")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d4d4d8")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        elements.append(t)
        elements.append(Spacer(1, 14))

        # Distribution plots
        if len(self.glomeruli) >= 1:
            df_rows = []
            for g in self.glomeruli:
                row = {
                    "Area_um2": float(getattr(g, "area_um2", 0.0) or 0.0),
                    "Cellularity_Density": float(getattr(g, "cellularity_density", 0.0) or 0.0),
                }
                if getattr(g, "stardist_count", -1) >= 0:
                    row["StarDist_Density"] = float(getattr(g, "stardist_density", 0.0) or 0.0)
                if getattr(g, "cellvit_count", -1) >= 0:
                    row["CellViT_Density"] = float(getattr(g, "cellvit_density", 0.0) or 0.0)
                df_rows.append(row)
            df = pd.DataFrame(df_rows)

            elements.append(Paragraph("Statistical Distributions", heading_style))
            fig_dens, fig_area = plot_distributions(df)
            elements.append(self._fig_to_rl_image(fig_dens, width_inches=6.5))
            elements.append(Spacer(1, 8))
            elements.append(self._fig_to_rl_image(fig_area, width_inches=6.5))
            elements.append(Spacer(1, 14))

        # Data table
        elements.append(PageBreak())
        elements.append(Paragraph(
            "Per-Glomerulus Morphometric Audit", heading_style,
        ))
        elements.append(Spacer(1, 8))

        rows = [["ID", "Pixels", "Area (\u00b5m\u00b2)",
                 "Nuclei Count", "Cellularity Density"]]
        for g in self.glomeruli:
            rows.append([
                "G{:03d}".format(g.gid),
                str(g.pixel_count),
                "{:.1f}".format(g.area_um2),
                str(g.nuclei_count),
                "{:.2f}".format(g.cellularity_density),
            ])
        tbl = Table(
            rows,
            colWidths=[0.8 * inch, 1.2 * inch, 1.5 * inch,
                       1.2 * inch, 1.8 * inch],
            repeatRows=1,
        )
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3ecf8e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#000000")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e4e4e7")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#fafafa")]),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        elements.append(tbl)

        doc.build(elements)
        gc.collect()
        return buf.getvalue()

    # ------------------------------------------------------------------
    #  Glomerulus Audit PDF
    # ------------------------------------------------------------------

    def generate_glomerulus_audit_pdf(self) -> bytes:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.units import inch
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table,
            TableStyle, PageBreak,
        )

        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf, pagesize=letter,
            topMargin=0.5 * inch, bottomMargin=0.5 * inch,
            leftMargin=0.6 * inch, rightMargin=0.6 * inch,
        )
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "Title", parent=styles["Title"],
            fontSize=16, leading=20,
            textColor=colors.HexColor("#1a1a1a"),
        )
        heading_style = ParagraphStyle(
            "Heading", parent=styles["Heading2"],
            fontSize=12, leading=16,
            textColor=colors.HexColor("#2e2e2e"),
        )
        body_style = ParagraphStyle(
            "Body", parent=styles["Normal"],
            fontSize=9, textColor=colors.HexColor("#52525b"),
        )

        elements = []
        elements.append(Paragraph(
            "Glomerular Morphometry &mdash; Individual Audit", title_style,
        ))
        elements.append(Paragraph(
            "Slide: {}".format(os.path.basename(self.slide_path)),
            body_style,
        ))
        elements.append(Spacer(1, 10))

        for idx, g in enumerate(self.glomeruli):
            if idx > 0:
                elements.append(PageBreak())

            elements.append(Paragraph(
                "Glomerulus G{:03d}".format(g.gid), heading_style,
            ))

            meta = [
                ["Area (\u00b5m\u00b2)", "{:.1f}".format(g.area_um2)],
                ["Nuclei Count", str(g.nuclei_count)],
                ["Cellularity Density",
                 "{:.2f} / 1000 \u00b5m\u00b2".format(g.cellularity_density)],
                ["Bounding Box (X, Y, W, H)",
                 "({}, {}, {}, {})".format(g.x, g.y, g.w, g.h)],
            ]
            t = Table(meta, colWidths=[2.2 * inch, 3.5 * inch])
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f4f4f5")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d4d4d8")),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]))
            elements.append(t)
            elements.append(Spacer(1, 8))

            if g.panel_fig_bytes:
                elements.append(
                    self._bytes_to_rl_image(g.panel_fig_bytes, width_inches=6.8)
                )

        doc.build(elements)
        gc.collect()
        return buf.getvalue()

