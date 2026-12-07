"""
Render 6 genuinely distinct pure-vector candidate figures for Fig. 3 and Fig. 4:
  - Fig3_Variant_A, Fig3_Variant_B, Fig3_Variant_C
  - Fig4_Variant_A, Fig4_Variant_B, Fig4_Variant_C

Strict objective standards:
  - Exact 159.20 mm double-column print width (451.276 pt, 1:1 ISO A4, no bbox_inches='tight')
  - TrueType subset fonts (pdf.fonttype = 42), 0 embedded raster bitmaps
  - 100% frozen audited Line 10 CSVs (zero modifications to upstream directories; zero code/Go-no-go leaks)
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
T1 = ROOT / "results" / "tables"
T2 = ROOT / "phase2_10m_embeddings" / "results" / "tables"
OUT_DIR = ROOT / "figure_gallery_user_selection_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

W_MM = 159.2
MM_TO_IN = 1.0 / 25.4

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "pdf.use14corefonts": False,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 6.8,
    "axes.titlesize": 7.2,
    "axes.labelsize": 6.7,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.3,
    "ytick.major.size": 2.3,
    "axes.edgecolor": "#2B3A42",
    "text.color": "#1E262C",
    "axes.labelcolor": "#1E262C",
    "xtick.color": "#2B3A42",
    "ytick.color": "#2B3A42",
    "figure.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})


def style_classic(ax, hide_top=True, hide_right=True, hgrid=False, vgrid=False):
    if hide_top:
        ax.spines["top"].set_visible(False)
    if hide_right:
        ax.spines["right"].set_visible(False)
    ax.grid(False)
    if hgrid:
        ax.yaxis.grid(True, color="#E6E9EC", lw=0.45, ls="--", zorder=0)
        ax.set_axisbelow(True)
    if vgrid:
        ax.xaxis.grid(True, color="#E6E9EC", lw=0.45, ls="--", zorder=0)
        ax.set_axisbelow(True)


def add_facet_header(fig, x0, y0, w, h, tag, title, bg="#F1F3F5"):
    fig.add_artist(Rectangle((x0, y0), w, h, transform=fig.transFigure, facecolor=bg, edgecolor="none", zorder=0))
    fig.text(x0 + 0.008, y0 + h * 0.5, tag, fontsize=9.2, fontweight="bold", va="center", ha="left", color="#11181C")
    fig.text(x0 + 0.032, y0 + h * 0.5, title, fontsize=6.9, fontweight="bold", va="center", ha="left", color="#1F2A33")


def fmt_p(p):
    if p >= 0.01:
        return f"P = {p:.3f}"
    if p >= 0.001:
        return f"P = {p:.4f}"
    m, e = f"{p:.1e}".split("e")
    sup = str(int(e)).translate(str.maketrans("-0123456789", "\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"))
    return f"P = {m}\u00d710{sup}"


def signed(v, d=3):
    return f"{v:+.{d}f}".replace("-", "\u2212")


def audit_pdf(pdf_path: Path, png_path: Path) -> dict:
    doc = pymupdf.open(str(pdf_path))
    pg = doc[0]
    w_mm = pg.rect.width * 25.4 / 72.0
    h_mm = pg.rect.height * 25.4 / 72.0
    n_imgs = len(pg.get_images(full=True))
    fonts = sorted(set(f[3] for f in pg.get_fonts(full=True)))
    doc.close()
    raw = pdf_path.read_bytes()
    has_img_tok = (b"/Subtype /Image" in raw) or (b"/Subtype/Image" in raw)
    assert abs(w_mm - W_MM) < 0.15, f"Width mismatch {pdf_path.name}: {w_mm}"
    assert n_imgs == 0 and not has_img_tok, f"Raster bitmap leaked into {pdf_path.name}"
    return {
        "file": pdf_path.name,
        "width_mm": round(w_mm, 2),
        "height_mm": round(h_mm, 2),
        "n_bitmaps": int(n_imgs),
        "raw_image_token": bool(has_img_tok),
        "fonts_count": len(fonts),
        "pdf_bytes": int(pdf_path.stat().st_size),
        "png_bytes": int(png_path.stat().st_size),
    }


def save_pair(fig, stem):
    pdf_p = OUT_DIR / f"{stem}.pdf"
    png_p = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    return audit_pdf(pdf_p, png_p)


# =============================================================================
# FIG 3 DATA LOADER (100% frozen Phase 1 tables)
# =============================================================================
FIG3_MODELS = [
    ("B5_TheoryFactorized_CHANS_Distillation", "B5: 1-km CHANS distil."),
    ("B3_NaiveBuffer_GBDT", "B3: Buffer GBDT"),
    ("B2_StaticLocal_GBDT", "B2: Static local GBDT"),
    ("B4_Metacommunity_RescueKernel", "B4: Rescue-kernel LMM"),
    ("B1_GLOBIO_PREDICTS_LMM", "B1: PREDICTS/GLOBIO LMM"),
    ("Nystrom_SBM", "Nystr\u00f6m 2026 SBM"),
    ("Nystrom_BRM", "Nystr\u00f6m 2026 BRM"),
    ("Nystrom_BTM", "Nystr\u00f6m 2026 BTM"),
]


def load_fig3_data():
    b_df = pd.read_csv(T1 / "five_baseline_benchmark_summary.csv")
    b_cs = b_df[(b_df["regime"] == "CrossStudy_NEE2026") & (b_df["target"] == "Scaled_Geometric_mean_abundance")].set_index("model")
    f_df = pd.read_csv(T1 / "five_baseline_fold_metrics.csv")
    f_cs = f_df[(f_df["regime"] == "CrossStudy_NEE2026") & (f_df["target"] == "Scaled_Geometric_mean_abundance")]
    perc = pd.read_csv(T1 / "percolation_curve_bins.csv")
    giant = perc[perc["metric"] == "percolation_giant_25km"].sort_values("h_low").reset_index(drop=True)
    edge = perc[perc["metric"] == "edge_density_25km"].sort_values("h_low").reset_index(drop=True)
    crop = pd.read_csv(T1 / "cropland_intensification_vs_expansion.csv")
    crop40 = crop[
        (crop["target"] == "Scaled_Species_richness")
        & (crop["method"] == "study_FE")
        & (crop["land_use"] == "Cropland")
        & (crop["interaction"] == "threshold")
        & (np.isclose(pd.to_numeric(crop["H_cut"], errors="coerce").fillna(-1.0), 0.40))
    ].set_index(["stratum", "habitat", "effect"])
    return b_cs, f_cs, giant, edge, crop40


# =============================================================================
# FIG 3 — VARIANT A: NEE Spatial-State Synthesis
# Dot-Whisker Benchmark | Dual-Axis Percolation Ribbon | Grouped Vertical Contrasts
# =============================================================================
def fig3_variant_a(b_cs, f_cs, giant, edge, crop40):
    TEAL, STEEL, OCHRE, BRICK, SLATE = "#1B7F79", "#4A749C", "#D9822B", "#B84A39", "#2B3A42"
    fig = plt.figure(figsize=(W_MM * MM_TO_IN, 154.0 * MM_TO_IN), dpi=300)

    # Panel a: Horizontal dot-whisker benchmark
    ax_a = fig.add_axes([0.215, 0.590, 0.275, 0.330])
    ax_a.axvline(0, color="#4A545C", lw=0.75, ls="--", zorder=1)
    ax_a.axvspan(0, 0.06, color="#E6F2F0", alpha=0.6, lw=0, zorder=0)
    ys = np.arange(len(FIG3_MODELS))[::-1]
    for yi, (mk, lbl) in zip(ys, FIG3_MODELS):
        row = b_cs.loc[mk]
        pr2, psd, wr2 = float(row["pooled_R2"]), float(row["pooled_R2_fold_sd"]), float(row["within_study_R2"])
        ax_a.errorbar(pr2, yi + 0.16, xerr=psd, fmt="o", color=STEEL if mk != "B5_TheoryFactorized_CHANS_Distillation" else TEAL, ms=4.2, elinewidth=0.95, capsize=0, mec="white", mew=0.35, zorder=4)
        ax_a.scatter([wr2], [yi - 0.16], s=18, marker="D", facecolor="white", edgecolor=OCHRE, lw=0.95, zorder=5)
        if mk in ("B5_TheoryFactorized_CHANS_Distillation", "Nystrom_SBM", "Nystrom_BTM"):
            ax_a.text(0.185, yi + 0.14, signed(pr2), ha="right", va="center", fontsize=5.4, color=TEAL if pr2 > 0 else "#4A545C", fontweight="bold" if pr2 > 0 else "normal")
    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([lbl for _, lbl in FIG3_MODELS], fontsize=5.8)
    ax_a.set_xlim(-0.46, 0.195)
    ax_a.set_xticks([-0.4, -0.2, 0.0, 0.15])
    ax_a.set_xticklabels(["\u22120.4", "\u22120.2", "0", "+0.15"])
    ax_a.set_ylim(-0.6, 7.6)
    ax_a.set_xlabel("Cross-study prediction R\u00b2")
    ax_a.set_title("1-km benchmark (scaled abund.)", fontsize=7.0, fontweight="bold", loc="left", pad=5)
    style_classic(ax_a)
    ax_a.spines["left"].set_visible(False)
    ax_a.tick_params(axis="y", length=0)
    leg_a = [
        Line2D([0], [0], marker="o", color=STEEL, lw=0.9, ms=3.8, label="Pooled \u00b1 1 fold s.d."),
        Line2D([0], [0], marker="D", color="none", mfc="white", mec=OCHRE, mew=0.95, ms=3.6, label="Within-study R\u00b2"),
    ]
    ax_a.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.40, -0.21), ncol=2, frameon=False, fontsize=5.2, handletextpad=0.25, columnspacing=0.8)
    fig.text(0.018, 0.945, "a", fontsize=9.8, fontweight="bold", va="bottom", ha="left")

    # Panel b: Dual-axis 25-km percolation curves
    ax_b = fig.add_axes([0.595, 0.565, 0.320, 0.355])
    ax_b2 = ax_b.twinx()
    xh = giant["h_mean"].to_numpy() * 100.0
    ax_b.axvspan(20, 40, color="#F3EFE9", alpha=0.85, lw=0, zorder=0)
    ax_b.axvline(20.5, color="#7A868E", lw=0.75, ls=":", zorder=1)
    ax_b.axvline(40.0, color=BRICK, lw=0.75, ls="--", zorder=1)
    ax_b.fill_between(xh, giant["ci_low"], giant["ci_high"], color=TEAL, alpha=0.18, lw=0, zorder=2)
    ax_b.plot(xh, giant["mean"], color=TEAL, lw=1.45, zorder=4, label="Giant component")
    ax_b2.fill_between(xh, edge["ci_low"], edge["ci_high"], color=BRICK, alpha=0.14, lw=0, zorder=2)
    ax_b2.plot(xh, edge["mean"], color=BRICK, lw=1.25, ls="--", zorder=4, label="Edge density")
    ax_b.text(22.0, 0.88, "20\u201340%\ntransition", fontsize=5.5, color="#556068", va="top")
    ax_b2.annotate("Peak: 0.216\n(35\u201340%)", xy=(37.3, 0.2164), xytext=(52, 0.238), fontsize=5.4, color=BRICK, fontweight="bold", arrowprops=dict(arrowstyle="-", color=BRICK, lw=0.65))
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, 1.02)
    ax_b2.set_ylim(0, 0.27)
    ax_b.set_xlabel("25-km natural habitat (%)")
    ax_b.set_ylabel("Giant-component fraction", color=TEAL)
    ax_b2.set_ylabel("Edge density (25 km)", color=BRICK)
    ax_b.tick_params(axis="y", colors=TEAL)
    ax_b2.tick_params(axis="y", colors=BRICK)
    ax_b.spines["top"].set_visible(False)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_color(BRICK)
    ax_b.spines["left"].set_color(TEAL)
    ax_b.set_title("25-km 2D landscape percolation (n = 31,097)", fontsize=6.9, fontweight="bold", loc="left", pad=5)
    fig.text(0.515, 0.945, "b", fontsize=9.8, fontweight="bold", va="bottom", ha="left")

    # Panel c: Grouped vertical point-interval cropland reversal (3 strata)
    ax_c = fig.add_axes([0.085, 0.095, 0.890, 0.340])
    strata = [("All", "Global (n = 31,097)"), ("Tropical", "Tropical (n = 12,279)"), ("Non-tropical", "Non-tropical (n = 18,818)")]
    ax_c.axhline(0, color="#4A545C", lw=0.75, ls="--", zorder=1)
    offsets = {("below", "expansion"): -0.27, ("below", "intensification"): -0.09, ("above", "expansion"): +0.09, ("above", "intensification"): +0.27}
    for si, (sk, slbl) in enumerate(strata):
        cx = si * 1.15
        if si > 0:
            ax_c.axvline(cx - 0.575, color="#DFE4E8", lw=0.65, ls="-")
        for hab in ("below", "above"):
            for eff in ("expansion", "intensification"):
                r = crop40.loc[(sk, hab, eff)]
                x = cx + offsets[(hab, eff)]
                est, lo, hi = float(r["estimate"]), float(r["ci_low"]), float(r["ci_high"])
                col = STEEL if eff == "expansion" else BRICK
                mk = "o" if hab == "below" else "s"
                mfc = col if hab == "below" else "white"
                ax_c.vlines(x, lo, hi, color=col, lw=1.1, zorder=3)
                ax_c.scatter([x], [est], s=28, marker=mk, facecolor=mfc, edgecolor=col, lw=1.1, zorder=5)
        rev = crop40.loc[(sk, "upper_minus_lower", "reversal_shift")]
        shift_v, p_v = float(rev["estimate"]), float(rev["wald_p"])
        ax_c.text(cx, 0.345, f"Reversal \u0394 = {signed(shift_v)} ({fmt_p(p_v)})", ha="center", va="bottom", fontsize=5.7, fontweight="bold" if sk == "Tropical" else "normal", color=BRICK if sk == "Tropical" else SLATE)
    ax_c.set_xticks([si * 1.15 for si in range(3)])
    ax_c.set_xticklabels([s[1] for s in strata], fontsize=6.4, fontweight="bold")
    ax_c.set_xlim(-0.55, 2.85)
    ax_c.set_ylim(-0.62, 0.43)
    ax_c.set_ylabel("Scaled richness contrast (study FE)")
    ax_c.set_title("Cropland expansion vs intensification across 40% natural-habitat threshold", fontsize=7.0, fontweight="bold", loc="left", pad=5)
    style_classic(ax_c, hgrid=True)
    leg_c = [
        Line2D([0], [0], marker="o", color=STEEL, mfc=STEEL, lw=0, ms=4.5, label="Expansion (<40% nat.)"),
        Line2D([0], [0], marker="s", color=STEEL, mfc="white", mew=1.1, lw=0, ms=4.5, label="Expansion (\u226540% nat.)"),
        Line2D([0], [0], marker="o", color=BRICK, mfc=BRICK, lw=0, ms=4.5, label="Intensification (<40% nat.)"),
        Line2D([0], [0], marker="s", color=BRICK, mfc="white", mew=1.1, lw=0, ms=4.5, label="Intensification (\u226540% nat.)"),
    ]
    ax_c.legend(handles=leg_c, loc="lower center", bbox_to_anchor=(0.50, -0.26), ncol=4, frameon=False, fontsize=5.5, handletextpad=0.3, columnspacing=0.9)
    fig.text(0.018, 0.455, "c", fontsize=9.8, fontweight="bold", va="bottom", ha="left")
    return save_pair(fig, "Fig3_Variant_A")


# =============================================================================
# FIG 3 — VARIANT B: Nature/Science Minimalist Editorial
# Diverging Lollipop Benchmark | Stacked 2-Row Percolation (No Dual Axis!) | Paired Slope-Reversal Arrows
# =============================================================================
def fig3_variant_b(b_cs, f_cs, giant, edge, crop40):
    MARINE, CYAN, CORAL, SLATE = "#00364E", "#0088A8", "#C8553D", "#60707C"
    fig = plt.figure(figsize=(W_MM * MM_TO_IN, 158.0 * MM_TO_IN), dpi=300)

    # Panel a: Diverging lollipop stems from 0 + connected within-study dot
    ax_a = fig.add_axes([0.215, 0.590, 0.275, 0.335])
    ax_a.axvline(0, color="#1F2428", lw=0.85, zorder=2)
    ys = np.arange(len(FIG3_MODELS))[::-1]
    for yi, (mk, lbl) in zip(ys, FIG3_MODELS):
        row = b_cs.loc[mk]
        pr2, psd, wr2 = float(row["pooled_R2"]), float(row["pooled_R2_fold_sd"]), float(row["within_study_R2"])
        col = MARINE if pr2 > 0 else CORAL
        ax_a.hlines(yi + 0.14, 0, pr2, color=col, lw=2.0, alpha=0.82, zorder=2)
        ax_a.errorbar(pr2, yi + 0.14, xerr=psd, fmt="o", color=col, ms=4.2, elinewidth=0.85, capsize=0, mec="white", mew=0.4, zorder=4)
        ax_a.hlines(yi - 0.16, 0, wr2, color=CYAN, lw=1.0, alpha=0.65, zorder=2)
        ax_a.scatter([wr2], [yi - 0.16], s=18, marker="s", facecolor="white", edgecolor=CYAN, lw=0.95, zorder=5)
        if mk in ("B5_TheoryFactorized_CHANS_Distillation", "Nystrom_SBM", "Nystrom_BTM"):
            ax_a.text(0.188, yi + 0.12, signed(pr2), ha="right", va="center", fontsize=5.4, color=col, fontweight="bold")
    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([lbl for _, lbl in FIG3_MODELS], fontsize=5.7)
    ax_a.set_xlim(-0.46, 0.198)
    ax_a.set_xticks([-0.4, -0.2, 0.0, 0.15])
    ax_a.set_xticklabels(["\u22120.4", "\u22120.2", "0", "+0.15"])
    ax_a.set_ylim(-0.6, 7.6)
    ax_a.set_xlabel("Cross-study R\u00b2 (scaled abund.)")
    ax_a.set_title("B5 flips 1-km pooled R\u00b2 positive", fontsize=7.0, fontweight="bold", loc="left", pad=5)
    style_classic(ax_a)
    ax_a.spines["left"].set_visible(False)
    ax_a.tick_params(axis="y", length=0)
    leg_a = [
        Line2D([0], [0], marker="o", color=MARINE, lw=1.5, ms=3.8, label="Pooled >0"),
        Line2D([0], [0], marker="o", color=CORAL, lw=1.5, ms=3.8, label="Pooled \u22640"),
        Line2D([0], [0], marker="s", color=CYAN, mfc="white", mew=0.95, lw=0.9, ms=3.6, label="Within"),
    ]
    ax_a.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.35, -0.21), ncol=3, frameon=False, fontsize=5.0, handletextpad=0.22, columnspacing=0.6)
    fig.text(0.018, 0.950, "a", fontsize=10.0, fontweight="bold", va="bottom", ha="left")

    # Panel b: Synchronized 2-row stacked percolation strips (zero dual-axis ambiguity!)
    ax_b1 = fig.add_axes([0.595, 0.755, 0.380, 0.170])
    ax_b2 = fig.add_axes([0.595, 0.560, 0.380, 0.160], sharex=ax_b1)
    xh = giant["h_mean"].to_numpy() * 100.0
    for axx in (ax_b1, ax_b2):
        axx.axvspan(20, 40, color="#EEF4F6", lw=0, zorder=0)
        axx.axvline(40, color=CORAL, lw=0.75, ls="--", zorder=1)
    ax_b1.fill_between(xh, giant["ci_low"], giant["ci_high"], color=MARINE, alpha=0.18, lw=0)
    ax_b1.plot(xh, giant["mean"], color=MARINE, lw=1.5)
    ax_b1.scatter([37.3, 42.4, 57.7], [0.144, 0.228, 0.594], s=14, color=MARINE, edgecolor="white", lw=0.4, zorder=5)
    ax_b1.text(42.5, 0.13, "0.144 \u2192 0.228 \u2192 0.594", fontsize=5.3, color=MARINE, fontweight="bold")
    ax_b1.set_ylim(0, 1.05)
    ax_b1.set_yticks([0, 0.5, 1.0])
    ax_b1.set_ylabel("Giant frac.", fontsize=6.0)
    ax_b1.set_title("25-km percolation & edge peak (stacked)", fontsize=7.0, fontweight="bold", loc="left", pad=4)
    style_classic(ax_b1)
    plt.setp(ax_b1.get_xticklabels(), visible=False)

    ax_b2.fill_between(xh, edge["ci_low"], edge["ci_high"], color=CORAL, alpha=0.18, lw=0)
    ax_b2.plot(xh, edge["mean"], color=CORAL, lw=1.35)
    ax_b2.scatter([37.3], [0.2164], s=18, color=CORAL, edgecolor="white", lw=0.45, zorder=5)
    ax_b2.text(43.0, 0.212, "Peak 0.216 (35\u201340%)", fontsize=5.4, color=CORAL, fontweight="bold", va="center")
    ax_b2.set_xlim(0, 100)
    ax_b2.set_ylim(0, 0.26)
    ax_b2.set_yticks([0, 0.1, 0.2])
    ax_b2.set_xlabel("25-km natural habitat (%)")
    ax_b2.set_ylabel("Edge dens.", fontsize=6.0)
    style_classic(ax_b2)
    fig.text(0.515, 0.950, "b", fontsize=10.0, fontweight="bold", va="bottom", ha="left")

    # Panel c: 3-column paired slope-reversal arrow diagram (X-crossing in Tropical!)
    strata = [("All", "Global (n = 31,097)"), ("Tropical", "Tropical (n = 12,279)"), ("Non-tropical", "Non-tropical (n = 18,818)")]
    fig.text(0.018, 0.458, "c", fontsize=10.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.048, 0.460, "Cropland expansion vs intensification reversal across 40% natural habitat (slope-crossing view)", fontsize=7.0, fontweight="bold", va="bottom", ha="left")
    for si, (sk, slbl) in enumerate(strata):
        ax_s = fig.add_axes([0.085 + si * 0.308, 0.095, 0.268, 0.330])
        ax_s.axhline(0, color="#8C969E", lw=0.7, ls="--", zorder=1)
        for eff, col, mk, dx in [("expansion", CYAN, "o", -0.05), ("intensification", CORAL, "D", +0.05)]:
            r_lo = crop40.loc[(sk, "below", eff)]
            r_hi = crop40.loc[(sk, "above", eff)]
            xs_p = [0 + dx, 1 + dx]
            ys_p = [float(r_lo["estimate"]), float(r_hi["estimate"])]
            los = [float(r_lo["ci_low"]), float(r_hi["ci_low"])]
            his = [float(r_lo["ci_high"]), float(r_hi["ci_high"])]
            ax_s.plot(xs_p, ys_p, color=col, lw=1.6, zorder=3)
            for xi, yi_v, lo_v, hi_v in zip(xs_p, ys_p, los, his):
                ax_s.vlines(xi, lo_v, hi_v, color=col, lw=1.0, alpha=0.8, zorder=2)
                ax_s.scatter([xi], [yi_v], s=28, marker=mk, color=col, edgecolor="white", lw=0.5, zorder=5)
        rev = crop40.loc[(sk, "upper_minus_lower", "reversal_shift")]
        sv, pv = float(rev["estimate"]), float(rev["wald_p"])
        ax_s.text(0.5, 0.36, f"\u0394 = {signed(sv)}\n{fmt_p(pv)}", ha="center", va="top", fontsize=5.6, fontweight="bold" if sk == "Tropical" else "normal", color=CORAL if sk == "Tropical" else SLATE)
        ax_s.set_xlim(-0.35, 1.35)
        ax_s.set_ylim(-0.62, 0.39)
        ax_s.set_xticks([0, 1])
        ax_s.set_xticklabels(["< 40% nat.", "\u2265 40% nat."], fontsize=6.0)
        ax_s.set_title(slbl, fontsize=6.5, fontweight="bold", pad=4, color=MARINE if sk == "Tropical" else "#1E262C")
        if si == 0:
            ax_s.set_ylabel("Scaled richness contrast")
        else:
            ax_s.set_yticklabels([])
        style_classic(ax_s, hgrid=True)
    leg_c = [
        Line2D([0], [0], marker="o", color=CYAN, lw=1.5, ms=4.2, label="Cropland expansion (Min \u2212 Primary)"),
        Line2D([0], [0], marker="D", color=CORAL, lw=1.5, ms=4.2, label="Cropland intensification (Intense \u2212 Min)"),
    ]
    fig.legend(handles=leg_c, loc="lower center", bbox_to_anchor=(0.52, 0.012), ncol=2, frameon=False, fontsize=5.8, handletextpad=0.35, columnspacing=1.5)
    return save_pair(fig, "Fig3_Variant_B")


# =============================================================================
# FIG 3 — VARIANT C: Macroecology & Econometrics Structured Facet Classic
# 2-Col Nyström Range-Bar Benchmark | Stepped Percolation + Support | Horizontal Forest Reversal Plot
# =============================================================================
def fig3_variant_c(b_cs, f_cs, giant, edge, crop40):
    NAVY, BURG, SAGE, TAUPE = "#1F3A5F", "#8C2D3E", "#3D6B52", "#9A6B42"
    fig = plt.figure(figsize=(W_MM * MM_TO_IN, 160.0 * MM_TO_IN), dpi=300)

    add_facet_header(fig, 0.02, 0.948, 0.47, 0.034, "a", "Cross-study 1-km benchmark (fold range & local R\u00b2)")
    add_facet_header(fig, 0.51, 0.948, 0.47, 0.034, "b", "25-km step-ribbon percolation phase diagram")

    # Panel a: 2-column Nyström-style split (Left = Pooled R² + fold min-max range bar; Right = Within-study R²)
    ax_a1 = fig.add_axes([0.210, 0.560, 0.165, 0.355])
    ax_a2 = fig.add_axes([0.390, 0.560, 0.095, 0.355], sharey=ax_a1)
    ys = np.arange(len(FIG3_MODELS))[::-1]
    ax_a1.axvline(0, color="#2B3A42", lw=0.75, ls="--")
    ax_a2.axvline(0, color="#2B3A42", lw=0.75, ls="--")
    for yi, (mk, lbl) in zip(ys, FIG3_MODELS):
        row = b_cs.loc[mk]
        pr2, wr2 = float(row["pooled_R2"]), float(row["within_study_R2"])
        sub_f = f_cs[f_cs["model"] == mk]["pooled_R2"].to_numpy()
        f_lo = float(sub_f.min()) if len(sub_f) else pr2 - float(row["pooled_R2_fold_sd"])
        f_hi = float(sub_f.max()) if len(sub_f) else pr2 + float(row["pooled_R2_fold_sd"])
        ax_a1.hlines(yi, f_lo, f_hi, color="#E3C7AE", lw=4.2, zorder=2)
        ax_a1.scatter([pr2], [yi], s=22, color=NAVY if pr2 > 0 else BURG, edgecolor="white", lw=0.4, zorder=4)
        ax_a2.hlines(yi, 0, wr2, color=SAGE if wr2 > 0 else BURG, lw=1.6, zorder=2)
        ax_a2.scatter([wr2], [yi], s=18, marker="D", color=SAGE if wr2 > 0 else BURG, edgecolor="white", lw=0.35, zorder=4)
    ax_a1.set_yticks(ys)
    ax_a1.set_yticklabels([lbl for _, lbl in FIG3_MODELS], fontsize=5.6)
    ax_a1.set_xlim(-0.52, 0.14)
    ax_a1.set_xticks([-0.4, -0.2, 0.0, 0.1])
    ax_a1.set_xticklabels(["\u22120.4", "\u22120.2", "0", ".1"], fontsize=5.4)
    ax_a1.set_xlabel("Pooled R\u00b2 (bar = fold range)", fontsize=5.8)
    style_classic(ax_a1)
    ax_a1.spines["left"].set_visible(False)
    ax_a1.tick_params(axis="y", length=0)

    ax_a2.set_xlim(-0.18, 0.04)
    ax_a2.set_xticks([-0.15, 0.0])
    ax_a2.set_xticklabels(["\u2212.15", "0"], fontsize=5.4)
    ax_a2.set_xlabel("Within R\u00b2", fontsize=5.8)
    style_classic(ax_a2)
    ax_a2.spines["left"].set_visible(False)
    ax_a2.tick_params(axis="y", length=0, labelleft=False)

    # Panel b: Binned step-ribbon percolation phase diagram + bottom sample-support bar
    ax_b = fig.add_axes([0.585, 0.625, 0.325, 0.290])
    ax_b2 = ax_b.twinx()
    ax_bn = fig.add_axes([0.585, 0.560, 0.325, 0.050], sharex=ax_b)
    xh = giant["h_mean"].to_numpy() * 100.0
    ax_b.axvspan(20, 40, color="#EEF2F5", lw=0, zorder=0)
    ax_b.step(xh, giant["mean"], where="mid", color=SAGE, lw=1.45, zorder=4)
    ax_b.fill_between(xh, giant["ci_low"], giant["ci_high"], step="mid", color=SAGE, alpha=0.18, lw=0)
    ax_b2.step(xh, edge["mean"], where="mid", color=TAUPE, lw=1.25, ls="--", zorder=4)
    ax_b2.fill_between(xh, edge["ci_low"], edge["ci_high"], step="mid", color=TAUPE, alpha=0.14, lw=0)
    ax_b.axvline(20.5, color=NAVY, lw=0.75, ls=":")
    ax_b.text(22.0, 0.99, "10-km richness\nhinge (20\u201321%)", fontsize=5.2, color=NAVY, fontweight="bold", va="top")
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, 1.05)
    ax_b2.set_ylim(0, 0.27)
    ax_b.set_ylabel("Giant fraction", color=SAGE, fontsize=6.0)
    ax_b2.set_ylabel("Edge density", color=TAUPE, fontsize=6.0)
    ax_b.tick_params(axis="y", colors=SAGE)
    ax_b2.tick_params(axis="y", colors=TAUPE)
    ax_b.spines["top"].set_visible(False)
    ax_b2.spines["top"].set_visible(False)
    plt.setp(ax_b.get_xticklabels(), visible=False)

    ax_bn.bar(xh, giant["n_sites"].to_numpy() / 1000.0, width=4.2, color="#9BA6B0", edgecolor="none")
    ax_bn.set_ylabel("k sites", fontsize=5.2)
    ax_bn.set_yticks([0, 2])
    ax_bn.set_xlabel("25-km natural habitat (%)")
    style_classic(ax_bn)

    # Panel c: Classic Ceaușu/fixest horizontal forest plot (12 effect rows grouped cleanly)
    add_facet_header(fig, 0.02, 0.455, 0.96, 0.034, "c", "Cropland expansion & intensification forest plot (study FE, 95% study-clustered CIs, 40% cut)")
    ax_c = fig.add_axes([0.235, 0.070, 0.440, 0.365])
    ax_c.axvline(0, color="#2B3A42", lw=0.8, ls="--", zorder=1)
    rows_f = []
    for sk, slbl in [("All", "Global"), ("Tropical", "Tropical"), ("Non-tropical", "Non-trop.")]:
        for hab, hlbl in [("below", "<40% nat."), ("above", "\u226540% nat.")]:
            for eff, elbl in [("expansion", "Expansion"), ("intensification", "Intensif.")]:
                r = crop40.loc[(sk, hab, eff)]
                rows_f.append((sk, f"{slbl} \u00b7 {hlbl} \u00b7 {elbl}", eff, hab, float(r["estimate"]), float(r["ci_low"]), float(r["ci_high"]), int(r["n_sites"])))
    yf = np.arange(len(rows_f))[::-1]
    # Shade Tropical block
    ax_c.axhspan(3.5, 7.5, color="#F7F1F2", lw=0, zorder=0)
    for y_i, (sk, lbl, eff, hab, est, lo, hi, ns) in zip(yf, rows_f):
        col = NAVY if eff == "expansion" else BURG
        mk = "o" if hab == "below" else "s"
        mfc = col if hab == "below" else "white"
        ax_c.hlines(y_i, lo, hi, color=col, lw=1.15, zorder=3)
        ax_c.scatter([est], [y_i], s=22, marker=mk, facecolor=mfc, edgecolor=col, lw=1.0, zorder=5)
        ax_c.text(0.34, y_i, f"{signed(est)} [{signed(lo, 2)}, {signed(hi, 2)}]", va="center", ha="left", fontsize=4.9, color=col if sk == "Tropical" else "#3A444C")
    ax_c.set_yticks(yf)
    ax_c.set_yticklabels([r[1] for r in rows_f], fontsize=5.3)
    ax_c.set_xlim(-0.62, 0.32)
    ax_c.set_ylim(-0.6, len(rows_f) - 0.4)
    ax_c.set_xlabel("Scaled richness contrast (95% CI)")
    style_classic(ax_c)
    ax_c.spines["left"].set_visible(False)
    ax_c.tick_params(axis="y", length=0)
    # Right-margin reversal shift summary table
    for idx_s, (sk, y_mid) in enumerate([("All", 9.5), ("Tropical", 5.5), ("Non-tropical", 1.5)]):
        rev = crop40.loc[(sk, "upper_minus_lower", "reversal_shift")]
        sv, pv = float(rev["estimate"]), float(rev["wald_p"])
        fig.text(0.985, 0.070 + (y_mid + 0.6) / len(rows_f) * 0.365, f"\u0394={signed(sv)}\n{fmt_p(pv)}", ha="right", va="center", fontsize=5.2, fontweight="bold" if sk == "Tropical" else "normal", color=BURG if sk == "Tropical" else "#4A545C")
    return save_pair(fig, "Fig3_Variant_C")


# =============================================================================
# FIG 4 DATA LOADER (100% frozen Phase 2 tables)
# =============================================================================
TARGETS_P2 = [
    ("Scaled_Geometric_mean_abundance", "Scaled abund.", "Abund."),
    ("Scaled_Species_richness", "Scaled rich.", "Rich."),
    ("log1p_Species_richness", "log(rich. + 1)", "Log rich."),
]
LADDER_P2 = [
    ("Nystrom_SBM", "SBM"),
    ("B2_StaticLocal_GBDT", "B2"),
    ("B5_TheoryFactorized_CHANS_Distillation", "B5"),
    ("P2_M2_10m_AlphaEarth_LinearProbe", "M2"),
    ("P2_M1_10m_PhysStruct_CHANS", "M1"),
    ("P2_M5_10m_Hybrid_Distillation", "M5"),
]
TAXA_P2 = ["Birds", "Plants", "Mammals", "Invertebrates", "Reptiles"]


def load_fig4_data():
    ceil = pd.read_csv(T2 / "dual_scale_spatial_ceiling.csv")
    bench = pd.read_csv(T2 / "phase2_benchmark_summary.csv").set_index(["regime", "model", "target"])
    pairs = pd.read_csv(T2 / "phase2_paired_significance.csv").set_index(["regime", "target", "model", "comparator", "metric"])
    prec = pd.read_csv(T2 / "phase2_coord_precision_stratified.csv").set_index(["regime", "stratum", "model", "target"])
    hinge = pd.read_csv(T2 / "phase2_percolation_10m_vs_1km.csv").set_index(["habitat_metric", "target"])
    zs = pd.read_csv(T2 / "biotime2_zeroshot_validation.csv")
    zs_strict = zs[(zs["scope"] == "BioTIME2_Strict_gt10km") & (zs["target"] == "log1p_Species_richness")].set_index("model")
    zpair = pd.read_csv(T2 / "biotime2_zeroshot_paired_tests.csv")
    zpair_s = zpair[(zpair["scope"] == "BioTIME2_Strict_gt10km") & (zpair["target"] == "log1p_Species_richness") & (zpair["metric"] == "within_study_R2") & (zpair["comparator"] == "ZS_1km_EarthEnv_Ridge")].set_index("model")
    taxa = pd.read_csv(T2 / "biotime2_zeroshot_by_taxon.csv")
    taxa_log = taxa[taxa["target"] == "log1p_Species_richness"].set_index(["taxon", "model"])
    return ceil, bench, pairs, prec, hinge, zs_strict, zpair_s, taxa_log


# =============================================================================
# FIG 4 — VARIANT A: NEE Spatial-State Synthesis (Refined 4-Panel Editorial)
# Ceiling+Inset | Paired Model Ladder | GPS Falsification + 500-m Cliff | BioTIME Dumbbell
# =============================================================================
def fig4_variant_a(ceil, bench, pairs, prec, hinge, zs_strict, zpair_s, taxa_log):
    TEAL, STEEL, OCHRE, BRICK, SLATE = "#1B7F79", "#4A749C", "#D9822B", "#B84A39", "#2B3A42"
    t_cols = [STEEL, OCHRE, TEAL]
    t_mks = ["o", "s", "D"]
    fig = plt.figure(figsize=(W_MM * MM_TO_IN, 162.0 * MM_TO_IN), dpi=300)

    # Panel a: Ceiling vs realized + zoom inset
    ax_a = fig.add_axes([0.082, 0.560, 0.335, 0.365])
    c_cs = ceil[ceil["regime"] == "CrossStudy_NEE2026"]
    parts = ["Grid_1km_EarthEnv", "Grid_100m_Pixel", "Grid_10m_Pixel", "Exact_Reported_Coords"]
    x_p = np.arange(len(parts))
    for (tk, tlbl, _), col, mk in zip(TARGETS_P2, t_cols, t_mks):
        ys = [float(c_cs[(c_cs["target"] == tk) & (c_cs["partition"] == p)]["within_study_R2_ceiling"].iloc[0]) for p in parts]
        ax_a.plot(x_p, ys, color=col, lw=1.25, marker=mk, ms=3.8, mfc=col, mec="white", mew=0.35, label=tlbl)
    ax_a.axhspan(0.895, 1.0, color="#ECEFF2", lw=0, zorder=0)
    ax_a.axhline(0.08, color=BRICK, lw=0.75, ls="--")
    ax_a.text(1.5, 0.945, "Identical-coord floor (10.5\u201314.6%)", ha="center", va="center", fontsize=5.3, color="#4A545C")
    ax_a.text(0.05, 0.095, "8% ref.", fontsize=5.3, color=BRICK, va="bottom")
    ax_a.set_xticks(x_p)
    ax_a.set_xticklabels(["1 km", "100 m", "10 m", "Exact"], fontsize=5.9)
    ax_a.set_ylim(0, 1.02)
    ax_a.set_ylabel("Within-study R\u00b2 ceiling / realized")
    ax_a.set_title("Spatial ceiling vs realized R\u00b2", fontsize=7.0, fontweight="bold", loc="left", pad=4)
    style_classic(ax_a)
    ax_a.legend(loc="lower right", bbox_to_anchor=(0.99, 0.56), frameon=False, fontsize=5.1, handletextpad=0.3, labelspacing=0.18)

    # Clean zoom inset inside panel a (strictly below legend!)
    ax_in = fig.add_axes([0.195, 0.612, 0.205, 0.132])
    ax_in.axhline(0.08, color=BRICK, lw=0.7, ls="--")
    ax_in.axhline(0.0, color="#6A747C", lw=0.55)
    for ti, ((tk, _, sh), col, mk) in enumerate(zip(TARGETS_P2, t_cols, t_mks)):
        w_b5 = float(bench.loc[("CrossStudy_NEE2026", "B5_TheoryFactorized_CHANS_Distillation", tk), "within_study_R2"])
        w_m5 = float(bench.loc[("CrossStudy_NEE2026", "P2_M5_10m_Hybrid_Distillation", tk), "within_study_R2"])
        w_gp = float(prec.loc[("CrossStudy_NEE2026", "HighPrec_GPS", "P2_M5_10m_Hybrid_Distillation", tk), "within_study_R2"])
        ax_in.plot([0, 1, 2], [w_b5, w_m5, w_gp], color=col, lw=1.0, marker=mk, ms=3.2)
    ax_in.set_xticks([0, 1, 2])
    ax_in.set_xticklabels(["1km B5", "10m M5", "GPS M5"], fontsize=4.9)
    ax_in.set_ylim(-0.012, 0.088)
    ax_in.set_yticks([0.0, 0.04, 0.08])
    ax_in.tick_params(labelsize=4.9)
    ax_in.set_title("Realized zoom", fontsize=5.3, fontweight="bold", pad=1.5)
    style_classic(ax_in)
    fig.text(0.018, 0.945, "a", fontsize=9.8, fontweight="bold", va="bottom", ha="left")

    # Panel b: 3-column paired model ladder (share y on col 1 & 2, generous gap before col 3!)
    fig.text(0.452, 0.945, "b", fontsize=9.8, fontweight="bold", va="bottom", ha="left")
    fig.text(0.478, 0.947, "Model ladder: Cross-study (solid) vs Spatial-block (dashed)", fontsize=6.6, fontweight="bold", va="bottom", ha="left")
    b_rects = [
        [0.502, 0.585, 0.132, 0.325],
        [0.650, 0.585, 0.132, 0.325],
        [0.842, 0.585, 0.135, 0.325],
    ]
    for ti, ((tk, tlbl, _), col, rect) in enumerate(zip(TARGETS_P2, t_cols, b_rects)):
        ax_b = fig.add_axes(rect)
        ax_b.axhline(0, color="#6A747C", lw=0.6, ls="--")
        xm = np.arange(len(LADDER_P2))
        for reg, ls, off in [("CrossStudy_NEE2026", "-", -0.09), ("SpatialBlock_Full31k", "--", +0.09)]:
            xp_l, yp_p, yp_w = [], [], []
            for mi, (mk, _) in enumerate(LADDER_P2):
                if (reg, mk, tk) in bench.index:
                    xp_l.append(mi + off)
                    yp_p.append(float(bench.loc[(reg, mk, tk), "pooled_R2"]))
                    yp_w.append(float(bench.loc[(reg, mk, tk), "within_study_R2"]))
            ax_b.plot(xp_l, yp_p, color=col, lw=0.95, ls=ls, marker="o", ms=3.2, mfc="white", mec=col, mew=0.85)
            ax_b.plot(xp_l, yp_w, color=SLATE, lw=0.95, ls=ls, marker="D", ms=3.0, mfc=SLATE if reg == "CrossStudy_NEE2026" else "white", mec=SLATE, mew=0.8)
        pw = float(pairs.loc[("CrossStudy_NEE2026", tk, "P2_M5_10m_Hybrid_Distillation", "B5_TheoryFactorized_CHANS_Distillation", "within_study_R2"), "wilcoxon_p"])
        if ti < 2:
            ax_b.text(0.52, 0.04, f"M5\u2212B5\n{fmt_p(pw)}", transform=ax_b.transAxes, ha="center", va="bottom", fontsize=4.9, color=SLATE, fontweight="bold")
            ax_b.set_ylim(-0.06, 0.08)
        else:
            ax_b.text(0.55, 0.94, f"M5\u2212B5\n{fmt_p(pw)}", transform=ax_b.transAxes, ha="center", va="top", fontsize=4.8, color=SLATE, fontweight="bold", bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.88))
            ax_b.set_ylim(-0.085, 0.315)
        ax_b.set_xticks(xm)
        ax_b.set_xticklabels([s for _, s in LADDER_P2], fontsize=5.0, rotation=35, ha="right")
        ax_b.set_title(tlbl, fontsize=6.1, fontweight="bold", color=col, pad=3)
        if ti == 0:
            ax_b.set_ylabel("Out-of-sample R\u00b2", fontsize=5.9)
        elif ti == 1:
            ax_b.set_yticklabels([])
        style_classic(ax_b)
    leg_b = [
        Line2D([0], [0], marker="o", color=SLATE, mfc="white", ms=3.5, lw=0.9, label="Pooled R\u00b2"),
        Line2D([0], [0], marker="D", color=SLATE, mfc=SLATE, ms=3.3, lw=0.9, label="Within R\u00b2 (CrossStudy)"),
        Line2D([0], [0], marker="D", color=SLATE, mfc="white", ls="--", ms=3.3, lw=0.9, label="Within R\u00b2 (SpatialBlock)"),
    ]
    fig.legend(handles=leg_b, loc="center", bbox_to_anchor=(0.745, 0.515), ncol=3, frameon=False, fontsize=5.2, handletextpad=0.25, columnspacing=0.7)

    # Panel c (stacked): Top = Coordinate-precision falsification; Bottom = Universal 500-m H*=25% cliff
    ax_c1 = fig.add_axes([0.085, 0.275, 0.390, 0.165])
    ax_c2 = fig.add_axes([0.085, 0.075, 0.390, 0.140])
    ax_c1.axhline(0, color="#5A646C", lw=0.65, ls="--")
    xt = np.arange(3)
    for ti, ((tk, _, sh), col) in enumerate(zip(TARGETS_P2, t_cols)):
        d_gps = float(prec.loc[("CrossStudy_NEE2026", "HighPrec_GPS", "P2_M5_10m_Hybrid_Distillation", tk), "within_study_R2"]) - float(prec.loc[("CrossStudy_NEE2026", "HighPrec_GPS", "B5_TheoryFactorized_CHANS_Distillation", tk), "within_study_R2"])
        d_crs = float(prec.loc[("CrossStudy_NEE2026", "Coarse_Rounded", "P2_M5_10m_Hybrid_Distillation", tk), "within_study_R2"]) - float(prec.loc[("CrossStudy_NEE2026", "Coarse_Rounded", "B5_TheoryFactorized_CHANS_Distillation", tk), "within_study_R2"])
        ax_c1.bar(ti - 0.17, d_gps, width=0.30, color=col, edgecolor="none", label="HighPrec GPS" if ti == 0 else "")
        ax_c1.bar(ti + 0.17, d_crs, width=0.30, facecolor="white", edgecolor=col, lw=1.0, hatch="///", label="Coarse coords" if ti == 0 else "")
        ax_c1.text(ti - 0.17, d_gps + 0.002, signed(d_gps), ha="center", va="bottom", fontsize=5.1, color=col, fontweight="bold")
        ax_c1.text(ti + 0.17, d_crs - (0.003 if d_crs < 0 else -0.002), signed(d_crs), ha="center", va="top" if d_crs < 0 else "bottom", fontsize=5.0, color="#4A545C")
    ax_c1.set_xticks(xt)
    ax_c1.set_xticklabels([s for _, _, s in TARGETS_P2], fontsize=5.9)
    ax_c1.set_ylim(-0.018, 0.052)
    ax_c1.set_ylabel("\u0394Within R\u00b2\n(M5 \u2212 B5)", fontsize=5.8)
    ax_c1.set_title("GPS natural falsification & in-sample 500-m hinge", fontsize=6.6, fontweight="bold", loc="left", pad=4)
    style_classic(ax_c1)
    ax_c1.legend(loc="upper left", frameon=False, fontsize=5.2, handlelength=1.1)

    # Bottom c2: H* = 25% in-sample slope ratios (OOF hinge Delta R2 <= 0 across 18 tests)
    ratios = [float(hinge.loc[("wc_nat_500m", tk), "slope_ratio_below_vs_above"]) for tk, _, _ in TARGETS_P2]
    y_h = np.arange(3)[::-1]
    ax_c2.barh(y_h, ratios, height=0.55, color=t_cols, alpha=0.86)
    ax_c2.axvline(1.0, color="#6A747C", lw=0.65, ls="--")
    for yi, rv in zip(y_h, ratios):
        ax_c2.text(rv + 0.12, yi, f"{rv:.2f}\u00d7 steeper (<25%)", va="center", ha="left", fontsize=5.5, fontweight="bold", color=SLATE)
    ax_c2.set_yticks(y_h)
    ax_c2.set_yticklabels([s for _, _, s in TARGETS_P2], fontsize=5.8)
    ax_c2.set_xlim(0, 8.2)
    ax_c2.set_xlabel("In-sample slope ratio at H* = 25% (500 m; OOF \u0394R\u00b2 \u2264 0)", fontsize=5.7)
    style_classic(ax_c2)
    fig.text(0.018, 0.455, "c", fontsize=9.8, fontweight="bold", va="bottom", ha="left")

    # Panel d: BioTIME 2.0 zero-shot dumbbell shift (>10 km)
    ax_d = fig.add_axes([0.640, 0.075, 0.335, 0.365])
    ax_d.axvline(0, color="#5A646C", lw=0.7, ls="--", zorder=1)
    rows_bt = [("All (>10 km\n102 studies)", float(zs_strict.loc["ZS_1km_EarthEnv_Ridge", "within_study_R2"]), float(zs_strict.loc["ZS_10m_Hybrid_RS_Distillation", "within_study_R2"]), True)]
    for tx in TAXA_P2:
        v1 = float(taxa_log.loc[(tx, "ZS_1km_EarthEnv_Ridge"), "within_study_R2"])
        v10 = float(taxa_log.loc[(tx, "ZS_10m_Hybrid_RS_Distillation"), "within_study_R2"])
        ns_t = int(taxa_log.loc[(tx, "ZS_10m_Hybrid_RS_Distillation"), "n_studies"])
        rows_bt.append((f"{tx} ({ns_t})", v1, v10, False))
    yd = np.arange(len(rows_bt))[::-1]
    ax_d.axhspan(4.5, 5.5, color="#EAF4F3", lw=0, zorder=0)
    for yi, (lbl, v1, v10, is_all) in zip(yd, rows_bt):
        ax_d.plot([v1, v10], [yi, yi], color=TEAL if v10 > v1 else BRICK, lw=1.6, zorder=2)
        ax_d.scatter([v1], [yi], s=22, facecolors="white", edgecolors=SLATE, lw=0.95, zorder=4)
        ax_d.scatter([v10], [yi], s=26, marker="D", facecolors=TEAL if v10 > v1 else BRICK, edgecolors="white", lw=0.4, zorder=5)
        ax_d.text(max(v1, v10) + 0.008, yi, signed(v10 - v1), va="center", ha="left", fontsize=5.4, fontweight="bold" if is_all else "normal", color=TEAL if v10 > v1 else BRICK)
    zp = zpair_s.loc["ZS_10m_Hybrid_RS_Distillation"]
    ax_d.text(0.02, 0.54, f"Overall \u0394 = {signed(float(zp['model_minus_1km']), 4)}\n95% CI [{signed(float(zp['ci_low']), 3)}, {signed(float(zp['ci_high']), 3)}]\n{fmt_p(float(zp['wilcoxon_p']))}", transform=ax_d.transAxes, ha="left", va="center", fontsize=5.1, color=TEAL, fontweight="bold")
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([r[0] for r in rows_bt], fontsize=5.8)
    ax_d.set_xlim(-0.20, 0.14)
    ax_d.set_xlabel("Zero-shot within-study R\u00b2 on log(rich. + 1)")
    ax_d.set_title("BioTIME 2.0 zero-shot (>10 km)", fontsize=7.0, fontweight="bold", loc="left", pad=4)
    style_classic(ax_d)
    leg_d = [
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=SLATE, mew=0.95, ms=4.0, label="1-km EarthEnv"),
        Line2D([0], [0], marker="D", color="none", mfc=TEAL, mec="white", mew=0.4, ms=4.2, label="10-m Hybrid RS"),
    ]
    ax_d.legend(handles=leg_d, loc="lower left", bbox_to_anchor=(0.01, 0.01), frameon=False, fontsize=5.2, handletextpad=0.25)
    fig.text(0.515, 0.455, "d", fontsize=9.8, fontweight="bold", va="bottom", ha="left")
    return save_pair(fig, "Fig4_Variant_A")


# =============================================================================
# FIG 4 — VARIANT B: Nature/Science Minimalist High-Whitespace Editorial
# Macro-Micro Trap Slopegraph | Diverging Butterfly Falsification | Kinked 2-Segment 25% Cliff | Zero-Shot ΔR² Lollipop
# =============================================================================
def fig4_variant_b(ceil, bench, pairs, prec, hinge, zs_strict, zpair_s, taxa_log):
    MARINE, CYAN, CORAL, INK = "#00364E", "#0088A8", "#C8553D", "#1E2428"
    fig = plt.figure(figsize=(W_MM * MM_TO_IN, 166.0 * MM_TO_IN), dpi=300)

    # Panel a (Top full width, 3 airy columns): CrossStudy Within-study R² trajectory + Pooled overlay highlighting Macro-Micro Trap!
    fig.text(0.018, 0.955, "a", fontsize=10.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.048, 0.957, "10-m distillation trajectory across held-out studies (exposing & curing the macro\u2013micro trap)", fontsize=7.0, fontweight="bold", va="bottom", ha="left")
    rects_4b = [
        [0.075, 0.580, 0.270, 0.345],
        [0.370, 0.580, 0.270, 0.345],
        [0.708, 0.580, 0.270, 0.345],
    ]
    for ti, ((tk, tlbl, _), rect) in enumerate(zip(TARGETS_P2, rects_4b)):
        ax_s = fig.add_axes(rect)
        ax_s.axhline(0, color="#6A747C", lw=0.75, ls="--", zorder=1)
        ax_s.axhspan(0, 0.08 if ti < 2 else 0.32, color="#F0F8FA", alpha=0.65, lw=0, zorder=0)
        xs_m, y_w, y_p = [], [], []
        for mi, (mk, _) in enumerate(LADDER_P2):
            if ("CrossStudy_NEE2026", mk, tk) in bench.index:
                xs_m.append(mi)
                y_w.append(float(bench.loc[("CrossStudy_NEE2026", mk, tk), "within_study_R2"]))
                y_p.append(float(bench.loc[("CrossStudy_NEE2026", mk, tk), "pooled_R2"]))
        ax_s.plot(xs_m, y_p, color=CYAN, lw=1.25, ls="--", marker="o", ms=3.8, mfc="white", mec=CYAN, mew=1.0, label="Pooled R\u00b2" if ti == 0 else "")
        ax_s.plot(xs_m, y_w, color=MARINE, lw=1.75, marker="D", ms=4.2, mfc=MARINE, mec="white", mew=0.45, label="Within-study R\u00b2" if ti == 0 else "")
        # Highlight M5 endpoint cleanly without overlapping pooled dots
        if ti == 0:
            ax_s.text(xs_m[-1], y_w[-1] + 0.005, signed(y_w[-1], 4), ha="center", va="bottom", fontsize=5.3, color=MARINE, fontweight="bold")
        elif ti == 1:
            ax_s.text(xs_m[-1], y_w[-1] - 0.006, signed(y_w[-1], 4), ha="center", va="top", fontsize=5.3, color=MARINE, fontweight="bold")
        else:
            ax_s.annotate("Macro\u2013micro trap\n(pool +0.273, within \u22120.019)", xy=(1, y_w[0]), xytext=(1.55, 0.125), fontsize=5.0, color=CORAL, fontweight="bold", arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.75))
            ax_s.annotate("Cured (+0.0265)", xy=(5, y_w[-1]), xytext=(3.05, 0.068), fontsize=5.1, color=MARINE, fontweight="bold", arrowprops=dict(arrowstyle="->", color=MARINE, lw=0.75))
        ax_s.set_xticks(np.arange(len(LADDER_P2)))
        ax_s.set_xticklabels([s for _, s in LADDER_P2], fontsize=5.6)
        ax_s.set_ylim(-0.045, 0.072 if ti < 2 else 0.320)
        if ti == 2:
            ax_s.set_ylim(-0.075, 0.320)
        ax_s.set_title(tlbl, fontsize=6.7, fontweight="bold", loc="left", pad=4, color=MARINE)
        if ti == 0:
            ax_s.set_ylabel("Cross-study R\u00b2")
            ax_s.legend(loc="lower right", frameon=False, fontsize=5.4)
        elif ti == 1:
            ax_s.set_yticklabels([])
        style_classic(ax_s)

    # Panel b (bottom-left): Diverging Butterfly Falsification Chart (HighPrec_GPS right vs Coarse_Rounded left!)
    ax_b = fig.add_axes([0.095, 0.085, 0.255, 0.355])
    ax_b.axvline(0, color=INK, lw=0.85, zorder=2)
    bf_rows = []
    for tk, _, sh in TARGETS_P2:
        for mk, msh in [("P2_M5_10m_Hybrid_Distillation", "M5\u2212B5"), ("P2_M2_10m_AlphaEarth_LinearProbe", "M2\u2212B5")]:
            dg = float(prec.loc[("CrossStudy_NEE2026", "HighPrec_GPS", mk, tk), "within_study_R2"]) - float(prec.loc[("CrossStudy_NEE2026", "HighPrec_GPS", "B5_TheoryFactorized_CHANS_Distillation", tk), "within_study_R2"])
            dc = float(prec.loc[("CrossStudy_NEE2026", "Coarse_Rounded", mk, tk), "within_study_R2"]) - float(prec.loc[("CrossStudy_NEE2026", "Coarse_Rounded", "B5_TheoryFactorized_CHANS_Distillation", tk), "within_study_R2"])
            bf_rows.append((f"{sh}\n{msh}", dg, dc))
    yb = np.arange(len(bf_rows))[::-1]
    for yi, (lbl, dg, dc) in zip(yb, bf_rows):
        ax_b.barh(yi + 0.16, dg, height=0.28, color=MARINE, edgecolor="none", label="HighPrec GPS" if yi == 5 else "")
        ax_b.barh(yi - 0.16, dc, height=0.28, color=CORAL, alpha=0.82, edgecolor="none", label="Coarse coords" if yi == 5 else "")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in bf_rows], fontsize=5.3)
    ax_b.set_xlim(-0.035, 0.048)
    ax_b.set_xticks([-0.03, 0, 0.03])
    ax_b.set_xlabel("\u0394Within-study R\u00b2")
    ax_b.set_title("GPS butterfly falsification", fontsize=6.8, fontweight="bold", loc="left", pad=4)
    style_classic(ax_b)
    ax_b.legend(loc="lower right", frameon=False, fontsize=5.1, handlelength=0.9)
    fig.text(0.018, 0.460, "b", fontsize=10.0, fontweight="bold", va="bottom", ha="left")

    # Panel c (bottom-middle): Actual Kinked 2-Segment Piecewise Hinge Curves at H* = 25% (500 m)!
    ax_c = fig.add_axes([0.425, 0.085, 0.235, 0.355])
    ax_c.axvspan(0, 25, color="#FDF0ED", lw=0, zorder=0)
    ax_c.axvline(25, color=CORAL, lw=1.0, ls="--", zorder=2)
    h_grid = np.linspace(0, 100, 201)
    for (tk, _, sh), col, ls in zip(TARGETS_P2, [MARINE, CYAN, "#2A9D8F"], ["-", "--", ":"]):
        r = hinge.loc[("wc_nat_500m", tk)]
        b_lo, b_hi, rat = float(r["slope_below"]), float(r["slope_above"]), float(r["slope_ratio_below_vs_above"])
        # Normalized hinge curve centered at H* = 25% (0 at H*=25%)
        h_frac = h_grid / 100.0
        y_kink = np.where(h_frac < 0.25, b_lo * (h_frac - 0.25), b_hi * (h_frac - 0.25))
        # Scale log richness by 1/3 so all 3 slopes sit cleanly on shared standardized response axis
        if tk == "log1p_Species_richness":
            y_kink = y_kink / 3.0
            sh_lbl = f"{sh} ({rat:.1f}\u00d7)"
        else:
            sh_lbl = f"{sh} ({rat:.1f}\u00d7)"
        ax_c.plot(h_grid, y_kink, color=col, lw=1.45, ls=ls, label=sh_lbl)
    ax_c.axhline(0, color="#9BA5AE", lw=0.5, ls=":")
    ax_c.text(27.5, -0.055, "Universal H* = 25%\n4.9\u20135.4\u00d7 steeper below", fontsize=5.3, color=CORAL, fontweight="bold", va="top")
    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(-0.115, 0.065)
    ax_c.set_xlabel("10-m natural cover (500 m, %)")
    ax_c.set_ylabel("Centred hinge response")
    ax_c.set_title("500-m piecewise cliff (n = 31k)", fontsize=6.7, fontweight="bold", loc="left", pad=4)
    style_classic(ax_c)
    ax_c.legend(loc="upper left", frameon=False, fontsize=5.1, handlelength=1.2)
    fig.text(0.365, 0.460, "c", fontsize=10.0, fontweight="bold", va="bottom", ha="left")

    # Panel d (bottom-right): BioTIME 2.0 >10 km horizontal ΔR² lollipop + bootstrap CI + concordance badges
    ax_d = fig.add_axes([0.755, 0.085, 0.225, 0.355])
    ax_d.axvline(0, color=INK, lw=0.75, ls="--", zorder=1)
    zp = zpair_s.loc["ZS_10m_Hybrid_RS_Distillation"]
    d_rows = [("All (>10km)", float(zp["model_minus_1km"]), float(zp["ci_low"]), float(zp["ci_high"]), float(zs_strict.loc["ZS_10m_Hybrid_RS_Distillation", "within_study_pair_concordance_halfcredit"]))]
    for tx in TAXA_P2:
        v1 = float(taxa_log.loc[(tx, "ZS_1km_EarthEnv_Ridge"), "within_study_R2"])
        v10 = float(taxa_log.loc[(tx, "ZS_10m_Hybrid_RS_Distillation"), "within_study_R2"])
        cc = float(taxa_log.loc[(tx, "ZS_10m_Hybrid_RS_Distillation"), "within_study_pair_concordance_halfcredit"])
        d_rows.append((tx, v10 - v1, None, None, cc))
    yd = np.arange(len(d_rows))[::-1]
    for yi, (lb, dv, clo, chi, cc) in zip(yd, d_rows):
        col = MARINE if dv > 0 else CORAL
        ax_d.hlines(yi, 0, dv, color=col, lw=1.7, zorder=2)
        if clo is not None:
            ax_d.hlines(yi, clo, chi, color=CYAN, lw=4.2, alpha=0.4, zorder=1.5)
        ax_d.scatter([dv], [yi], s=26, color=col, edgecolor="white", lw=0.45, zorder=4)
        ax_d.text(max(dv, 0) + 0.005, yi, f"{signed(dv)} (C={cc:.2f})", va="center", ha="left", fontsize=4.7, color=col, fontweight="bold" if yi == 5 else "normal")
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([r[0] for r in d_rows], fontsize=5.5)
    ax_d.set_xlim(-0.02, 0.195)
    ax_d.set_xticks([0, 0.06, 0.12])
    ax_d.set_xlabel("Zero-shot \u0394within R\u00b2 (10m\u22121km)")
    ax_d.set_title(f"BioTIME 2.0 ({fmt_p(float(zp['wilcoxon_p']))})", fontsize=6.4, fontweight="bold", loc="left", pad=4)
    style_classic(ax_d)
    fig.text(0.680, 0.460, "d", fontsize=10.0, fontweight="bold", va="bottom", ha="left")
    return save_pair(fig, "Fig4_Variant_B")


# =============================================================================
# FIG 4 — VARIANT C: Macroecology & Econometrics Structured Facet Classic
# Paired Bootstrap ΔR² Forest | 2-Col GPS Matrix | Multi-Radius Percolation Ratios | Dual-Metric BioTIME
# =============================================================================
def fig4_variant_c(ceil, bench, pairs, prec, hinge, zs_strict, zpair_s, taxa_log):
    NAVY, BURG, SAGE, TAUPE = "#1F3A5F", "#8C2D3E", "#3D6B52", "#9A6B42"
    fig = plt.figure(figsize=(W_MM * MM_TO_IN, 166.0 * MM_TO_IN), dpi=300)

    add_facet_header(fig, 0.02, 0.950, 0.47, 0.033, "a", "Paired bootstrap \u0394R\u00b2 (M5 \u2212 B5, 95% CI)")
    add_facet_header(fig, 0.51, 0.950, 0.47, 0.033, "b", "Coordinate-precision falsification matrix")

    # Panel a: Paired bootstrap forest plot (M5 - B5 across CrossStudy & SpatialBlock x 3 targets x Pooled/Within)
    ax_a = fig.add_axes([0.160, 0.560, 0.320, 0.365])
    ax_a.axvline(0, color="#2B3A42", lw=0.75, ls="--", zorder=1)
    p_rows = []
    for reg, rsh in [("CrossStudy_NEE2026", "CrossStudy"), ("SpatialBlock_Full31k", "SpatialBlk")]:
        for tk, _, tsh in TARGETS_P2:
            rp = pairs.loc[(reg, tk, "P2_M5_10m_Hybrid_Distillation", "B5_TheoryFactorized_CHANS_Distillation", "pooled_R2")]
            rw = pairs.loc[(reg, tk, "P2_M5_10m_Hybrid_Distillation", "B5_TheoryFactorized_CHANS_Distillation", "within_study_R2")]
            p_rows.append((f"{rsh}\n{tsh}", float(rp["model_minus_comparator"]), float(rp["ci_low"]), float(rp["ci_high"]), float(rp["wilcoxon_p"]), float(rw["model_minus_comparator"]), float(rw["ci_low"]), float(rw["ci_high"]), float(rw["wilcoxon_p"])))
    ya = np.arange(len(p_rows))[::-1]
    ax_a.axhspan(-0.5, 2.5, color="#F4F6F8", lw=0, zorder=0)
    for yi, (lbl, dp, plo, phi, pp, dw, wlo, whi, pw) in zip(ya, p_rows):
        ax_a.hlines(yi + 0.16, plo, phi, color=NAVY, lw=1.15, zorder=3)
        ax_a.scatter([dp], [yi + 0.16], s=20, color=NAVY, edgecolor="white", lw=0.35, zorder=4)
        ax_a.hlines(yi - 0.16, wlo, whi, color=SAGE, lw=1.15, zorder=3)
        ax_a.scatter([dw], [yi - 0.16], s=20, marker="D", color=SAGE, edgecolor="white", lw=0.35, zorder=4)
        ax_a.text(0.275, yi, f"{pp:.2g} / {pw:.2g}" if pp >= 1e-3 and pw >= 1e-3 else f"{pp:.1e}/{pw:.1e}", va="center", ha="right", fontsize=4.5, color="#3A444C")
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([r[0] for r in p_rows], fontsize=5.2)
    ax_a.set_xlim(-0.030, 0.280)
    ax_a.set_xticks([0, 0.05, 0.10, 0.15])
    ax_a.set_xlabel("\u0394R\u00b2 (M5 \u2212 B5, 2,000-study bootstrap 95% CI)", fontsize=5.7)
    style_classic(ax_a)
    ax_a.spines["left"].set_visible(False)
    ax_a.tick_params(axis="y", length=0)
    leg_a = [
        Line2D([0], [0], marker="o", color=NAVY, lw=1.1, ms=3.8, label="Pooled \u0394R\u00b2"),
        Line2D([0], [0], marker="D", color=SAGE, lw=1.1, ms=3.6, label="Within-study \u0394R\u00b2"),
    ]
    ax_a.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.45, -0.21), ncol=2, frameon=False, fontsize=5.2)

    # Panel b: 2-column GPS vs Coarse matrix (B5, M2, M5 within-study R² across all 3 targets)
    for si, (strat, slbl) in enumerate([("HighPrec_GPS", "HighPrec GPS (n=334)"), ("Coarse_Rounded", "Coarse coords (n=111)")]):
        ax_m = fig.add_axes([0.585 + si * 0.200, 0.555, 0.175, 0.355])
        ax_m.axvline(0, color="#2B3A42", lw=0.65, ls="--")
        yt = np.arange(3)[::-1]
        m_specs = [("B5_TheoryFactorized_CHANS_Distillation", "1-km B5", TAUPE, "o", +0.22), ("P2_M2_10m_AlphaEarth_LinearProbe", "10-m M2", BURG, "s", 0.0), ("P2_M5_10m_Hybrid_Distillation", "10-m M5", NAVY, "D", -0.22)]
        for yi, (tk, _, tsh) in zip(yt, TARGETS_P2):
            for mk, mlbl, col, shp, off in m_specs:
                v = float(prec.loc[("CrossStudy_NEE2026", strat, mk, tk), "within_study_R2"])
                ax_m.hlines(yi + off, 0, v, color=col, lw=1.35, alpha=0.8)
                ax_m.scatter([v], [yi + off], s=20, marker=shp, color=col, edgecolor="white", lw=0.35, zorder=4)
        ax_m.set_yticks(yt)
        if si == 0:
            ax_m.set_yticklabels([s for _, _, s in TARGETS_P2], fontsize=5.8)
        else:
            ax_m.set_yticklabels([])
            ax_m.spines["left"].set_visible(False)
            ax_m.tick_params(axis="y", length=0)
        ax_m.set_xlim(-0.042, 0.042)
        ax_m.set_xticks([-0.03, 0, 0.03])
        ax_m.set_xticklabels(["\u2212.03", "0", "+.03"], fontsize=5.3)
        ax_m.set_title(slbl, fontsize=5.9, fontweight="bold", pad=3, color=NAVY if si == 0 else BURG)
        ax_m.set_xlabel("Within-study R\u00b2", fontsize=5.7)
        style_classic(ax_m)
    leg_m = [Line2D([0], [0], marker=shp, color=col, lw=1.1, ms=3.8, label=lb) for _, lb, col, shp, _ in [("B5", "1-km B5", TAUPE, "o", 0), ("M2", "10-m AlphaEarth", BURG, "s", 0), ("M5", "10-m M5", NAVY, "D", 0)]]
    fig.legend(handles=leg_m, loc="center", bbox_to_anchor=(0.76, 0.500), ncol=3, frameon=False, fontsize=5.1, handletextpad=0.25, columnspacing=0.7)

    # Facet headers c & d
    add_facet_header(fig, 0.02, 0.440, 0.47, 0.033, "c", "Habitat cliff convergence (10 km \u2192 150 m)")
    add_facet_header(fig, 0.51, 0.440, 0.47, 0.033, "d", "BioTIME 2.0 (>10 km): within R\u00b2 & Spearman \u03c1")

    # Panel c: Multi-scale percolation comparison across ALL 3 radii (10 km, 500 m, 150 m)
    ax_c = fig.add_axes([0.135, 0.105, 0.345, 0.310])
    radii = [("H_nat_10km", "1-km (10 km)"), ("wc_nat_500m", "10-m (500 m)"), ("wc_nat_150m", "10-m (150 m)")]
    yr = np.arange(len(radii))[::-1]
    t_pal = [NAVY, TAUPE, SAGE]
    offs = [+0.22, 0.0, -0.22]
    ax_c.axvline(0.0, color="#2B3A42", lw=0.6)
    ax_c.axvline(1.0, color="#6A747C", lw=0.65, ls="--")
    for ri, (rk, rlbl) in zip(yr, radii):
        for (tk, _, sh), col, off in zip(TARGETS_P2, t_pal, offs):
            row = hinge.loc[(rk, tk)]
            rat = float(row["slope_ratio_below_vs_above"])
            hstar = float(row["best_H_star"]) * 100.0
            ax_c.barh(ri + off, rat, height=0.19, color=col, alpha=0.88, label=sh if ri == 2 else "")
            if rat >= 0:
                ax_c.text(rat + 0.15, ri + off, f"{rat:.2f}\u00d7 (H*={hstar:.0f}%)", va="center", ha="left", fontsize=4.9, color=col, fontweight="bold" if rk == "wc_nat_500m" else "normal")
            else:
                ax_c.text(0.15, ri + off, f"\u2212{abs(rat):.2f}\u00d7 (H*={hstar:.0f}%)", va="center", ha="left", fontsize=4.9, color=col)
    ax_c.set_yticks(yr)
    ax_c.set_yticklabels([r[1] for r in radii], fontsize=5.8, fontweight="bold")
    ax_c.set_xlim(-2.4, 9.6)
    ax_c.set_xticks([-2, 0, 2, 4, 6, 8])
    ax_c.set_xlabel("Below-threshold / above-threshold slope multiplier")
    style_classic(ax_c)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.50, -0.21), ncol=3, frameon=False, fontsize=5.2, handlelength=0.95, columnspacing=0.8)

    # Panel d: Dual-metric BioTIME 2.0 (left = Within R²; right = Mean within-study Spearman ρ)
    ax_d1 = fig.add_axes([0.615, 0.105, 0.175, 0.310])
    ax_d2 = fig.add_axes([0.810, 0.105, 0.165, 0.310], sharey=ax_d1)
    bt_rows = [("All (102)", float(zs_strict.loc["ZS_1km_EarthEnv_Ridge", "within_study_R2"]), float(zs_strict.loc["ZS_10m_Hybrid_RS_Distillation", "within_study_R2"]), float(zs_strict.loc["ZS_1km_EarthEnv_Ridge", "within_study_rho_mean"]), float(zs_strict.loc["ZS_10m_Hybrid_RS_Distillation", "within_study_rho_mean"]))]
    for tx in TAXA_P2:
        bt_rows.append((
            tx,
            float(taxa_log.loc[(tx, "ZS_1km_EarthEnv_Ridge"), "within_study_R2"]),
            float(taxa_log.loc[(tx, "ZS_10m_Hybrid_RS_Distillation"), "within_study_R2"]),
            float(taxa_log.loc[(tx, "ZS_1km_EarthEnv_Ridge"), "within_study_rho_mean"]),
            float(taxa_log.loc[(tx, "ZS_10m_Hybrid_RS_Distillation"), "within_study_rho_mean"]),
        ))
    yd = np.arange(len(bt_rows))[::-1]
    ax_d1.axvline(0, color="#2B3A42", lw=0.65, ls="--")
    ax_d2.axvline(0, color="#2B3A42", lw=0.65, ls="--")
    ax_d1.axhspan(4.5, 5.5, color="#EEF3F7", lw=0, zorder=0)
    ax_d2.axhspan(4.5, 5.5, color="#EEF3F7", lw=0, zorder=0)
    for yi, (lb, r1, r10, p1, p10) in zip(yd, bt_rows):
        ax_d1.plot([r1, r10], [yi, yi], color=NAVY if r10 > r1 else BURG, lw=1.4)
        ax_d1.scatter([r1], [yi], s=18, facecolors="white", edgecolors=TAUPE, lw=0.95, zorder=4)
        ax_d1.scatter([r10], [yi], s=22, marker="D", facecolors=NAVY if r10 > r1 else BURG, edgecolors="white", lw=0.35, zorder=5)
        ax_d2.plot([p1, p10], [yi, yi], color=SAGE if p10 > p1 else BURG, lw=1.4)
        ax_d2.scatter([p1], [yi], s=18, facecolors="white", edgecolors=TAUPE, lw=0.95, zorder=4)
        ax_d2.scatter([p10], [yi], s=22, marker="D", facecolors=SAGE if p10 > p1 else BURG, edgecolors="white", lw=0.35, zorder=5)
    ax_d1.set_yticks(yd)
    ax_d1.set_yticklabels([r[0] for r in bt_rows], fontsize=5.7)
    ax_d1.set_xlim(-0.19, 0.08)
    ax_d1.set_xticks([-0.15, 0, 0.05])
    ax_d1.set_xticklabels(["\u2212.15", "0", "+.05"], fontsize=5.3)
    ax_d1.set_xlabel("Within R\u00b2", fontsize=5.8)
    style_classic(ax_d1)
    ax_d1.spines["left"].set_visible(False)
    ax_d1.tick_params(axis="y", length=0)

    ax_d2.set_xlim(-0.04, 0.24)
    ax_d2.set_xticks([0, 0.1, 0.2])
    ax_d2.set_xticklabels(["0", ".1", ".2"], fontsize=5.3)
    ax_d2.set_xlabel("Mean within \u03c1", fontsize=5.8)
    style_classic(ax_d2)
    ax_d2.spines["left"].set_visible(False)
    ax_d2.tick_params(axis="y", length=0, labelleft=False)
    leg_d = [
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=TAUPE, mew=0.95, ms=3.8, label="1-km EarthEnv"),
        Line2D([0], [0], marker="D", color="none", mfc=NAVY, mec="white", ms=4.0, label="10-m Hybrid RS"),
    ]
    fig.legend(handles=leg_d, loc="lower center", bbox_to_anchor=(0.79, 0.015), ncol=2, frameon=False, fontsize=5.1, handletextpad=0.25, columnspacing=0.9)
    return save_pair(fig, "Fig4_Variant_C")


def main():
    print("Loading Fig 3 frozen data...")
    b_cs, f_cs, giant, edge, crop40 = load_fig3_data()
    audits = {
        "Fig3_Variant_A": fig3_variant_a(b_cs, f_cs, giant, edge, crop40),
        "Fig3_Variant_B": fig3_variant_b(b_cs, f_cs, giant, edge, crop40),
        "Fig3_Variant_C": fig3_variant_c(b_cs, f_cs, giant, edge, crop40),
    }
    print("Loading Fig 4 frozen data...")
    ceil, bench, pairs, prec, hinge, zs_strict, zpair_s, taxa_log = load_fig4_data()
    audits["Fig4_Variant_A"] = fig4_variant_a(ceil, bench, pairs, prec, hinge, zs_strict, zpair_s, taxa_log)
    audits["Fig4_Variant_B"] = fig4_variant_b(ceil, bench, pairs, prec, hinge, zs_strict, zpair_s, taxa_log)
    audits["Fig4_Variant_C"] = fig4_variant_c(ceil, bench, pairs, prec, hinge, zs_strict, zpair_s, taxa_log)

    (OUT_DIR / "audit_fig3_fig4.json").write_text(json.dumps(audits, indent=2), encoding="utf-8")
    print(json.dumps(audits, indent=2))
    print("ALL 6 VARIANTS FOR FIG 3 & FIG 4 PASSED PURE-VECTOR 159.2 mm 0-BITMAP AUDIT!")


if __name__ == "__main__":
    main()
