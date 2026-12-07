"""
Render 3 genuinely distinct, publication-native ML/DL architecture diagrams for
FactorizedNeuralCHANS (M4), RSOnlyMicroFoundationNet (M4_RSOnly), Study-Grouped
Multi-Objective Loss, and Outer-Fold-Isolated Hybrid Distillation (M5):

  - ArchFig_Variant_A: Nature Machine Intelligence / AlphaFold Editorial Pipeline
  - ArchFig_Variant_B: NeurIPS / ICML / ICLR Clean Schematic Tensor-Operator Graph
  - ArchFig_Variant_C: Nature Methods / Science Dual-Track Modular Blueprint

100% exact to phase2_10m_embeddings/scripts/02_phase2_10m_gpu_benchmark.py.
Strict objective standards:
  - Exact 159.20 mm double-column print width (451.276 pt, 1:1 ISO A4, no bbox_inches='tight')
  - TrueType subset fonts (pdf.fonttype = 42), 0 embedded raster bitmaps, 0 tool/hardware leaks
"""
import json
import re
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figure_gallery_user_selection_v2"
ART_DIR = Path(r"relative_workspace_path")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR.mkdir(parents=True, exist_ok=True)

W_MM = 159.2
MM_TO_IN = 1.0 / 25.4

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "pdf.use14corefonts": False,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "figure.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#2B3A42", lw=0.75, pad=0.0, r=1.4, ls="-", alpha=1.0, zorder=3):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def sbox(ax, x, y, w, h, fc="#FFFFFF", ec="#2B3A42", lw=0.7, ls="-", alpha=1.0, zorder=3):
    patch = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, alpha=alpha, zorder=zorder)
    ax.add_patch(patch)
    return patch


def op_circle(ax, cx, cy, rad, symbol, fc="#FFFFFF", ec="#1E262C", lw=0.85, fs=7.5, color="#1E262C", zorder=6):
    ax.add_patch(Circle((cx, cy), rad, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder))
    ax.text(cx, cy, symbol, ha="center", va="center", fontsize=fs, fontweight="bold", color=color, zorder=zorder + 1)


def arrow(ax, p0, p1, color="#2B3A42", lw=0.85, ls="-", ms=7.0, rad=0.0, zorder=5):
    arr = FancyArrowPatch(
        p0, p1,
        arrowstyle="-|>",
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}" if rad != 0 else "arc3,rad=0.0",
        shrinkA=0.0, shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def ortho_arrow(ax, pts, color="#2B3A42", lw=0.82, ls="-", ms=6.8, zorder=5):
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, ms=ms, zorder=zorder)


def make_canvas(w_mm, h_mm):
    fig = plt.figure(figsize=(w_mm * MM_TO_IN, h_mm * MM_TO_IN), dpi=300)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, w_mm)
    ax.set_ylim(0, h_mm)
    ax.axis("off")
    return fig, ax


def audit_and_save(fig, stem):
    pdf_p = OUT_DIR / f"{stem}.pdf"
    png_p = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    doc = pymupdf.open(str(pdf_p))
    pg = doc[0]
    w_mm = round(pg.rect.width * 25.4 / 72.0, 2)
    h_mm = round(pg.rect.height * 25.4 / 72.0, 2)
    n_imgs = len(pg.get_images(full=True))
    txt = pg.get_text()
    doc.close()
    raw_img = (b"/Subtype /Image" in pdf_p.read_bytes()) or (b"/Subtype/Image" in pdf_p.read_bytes())
    pat = re.compile(r"(draft_only|todo|fixme|pilot|go/no-go)", re.I)
    leaks = pat.findall(txt)
    assert abs(w_mm - W_MM) < 0.15, f"Width mismatch: {w_mm}"
    assert n_imgs == 0 and not raw_img, f"Raster bitmap leaked into {stem}!"
    assert not leaks, f"Forbidden leak in {stem}: {leaks}"
    shutil.copy2(png_p, ART_DIR / f"{stem}.png")
    return {
        "file": pdf_p.name,
        "width_mm": w_mm,
        "height_mm": h_mm,
        "n_bitmaps": n_imgs,
        "raw_image_token": raw_img,
        "leaks": leaks,
        "pdf_bytes": pdf_p.stat().st_size,
        "png_bytes": png_p.stat().st_size,
    }


# =============================================================================
# VARIANT A — Nature Machine Intelligence / AlphaFold Editorial Pipeline
# Harmonized with Group A NEE palette (Teal, Steel, Ochre, Brick, Slate)
# =============================================================================
def arch_variant_a():
    H = 118.0
    fig, ax = make_canvas(W_MM, H)

    TEAL, STEEL, OCHRE, BRICK, SLATE = "#1B7F79", "#4A749C", "#D9822B", "#B84A39", "#2B3A42"
    INK = "#1E262C"

    # Subtle stage header rails across top
    stages = [
        (2.5, 31.0, "a  Multi-scale inputs", "#EEF3F7", STEEL),
        (35.5, 79.0, "b  FactorizedNeuralCHANS (M4, 3-seed inner-CV ensemble)", "#EAF4F3", TEAL),
        (116.5, 40.2, "c  Loss & hybrid distillation", "#FBF2EA", OCHRE),
    ]
    for sx, sw, stitle, sbg, scol in stages:
        rbox(ax, sx, H - 8.2, sw, 5.8, fc=sbg, ec="none", r=1.1, zorder=1)
        ax.text(sx + 1.8, H - 5.3, stitle, ha="left", va="center", fontsize=6.1, fontweight="bold", color=scol)

    # Subtle enclosure for NeuralCHANS M4 core
    rbox(ax, 35.5, 29.0, 79.0, 79.2, fc="#FAFCFC", ec="#C8D6D8", lw=0.65, ls="--", r=1.8, zorder=1)

    # --- STAGE 1: 4 Multi-Scale Input Cards (left column, x=2.5..33.5) ---
    inputs = [
        (86.5, 19.5, STEEL, "#F0F5FA", "Macro species-pool\n" + r"$\mathbf{x}_{\mathrm{pool}}$", "1-km climate & cover\n2–30 km rescue kernels\nBiome · Realm · Taxon"),
        (60.0, 21.5, TEAL, "#EBF6F5", "10-m micro-habitat\n" + r"$\mathbf{x}_{\mathrm{micro}}\in\mathbb{R}^{246}$", "AlphaEarth e₁₀, e₁₅₀ (128)\nMicro-edge e₁₀−e₁₅₀ (64)\nGeom/drift (14) · Struct (40)"),
        (45.5, 11.5, OCHRE, "#FDF6ED", "1-km macro gate\n" + r"$\mathbf{x}_{\mathrm{gate}}\in\mathbb{R}^{46}$", "Multi-radius cover + rescue"),
        (29.8, 12.8, BRICK, "#FBF0EE", "CHANS disturbance\n" + r"$\mathbf{x}_{\mathrm{chans}}$", "Land use · GPW velocity\n25-km percolation · 150-m"),
    ]
    for y0, bh, col, bg, ttl, sub in inputs:
        rbox(ax, 2.5, y0, 31.0, bh, fc=bg, ec=col, lw=0.85, r=1.4, zorder=3)
        ax.add_patch(Rectangle((2.5, y0 + bh - 1.2), 31.0, 1.2, facecolor=col, edgecolor="none", zorder=4))
        ax.text(4.0, y0 + bh - 3.0, ttl, ha="left", va="top", fontsize=5.8, fontweight="bold", color=col, linespacing=1.12, zorder=5)
        ax.text(4.0, y0 + 1.5, sub, ha="left", va="bottom", fontsize=4.8, color="#3A4750", linespacing=1.15, zorder=5)

    # --- STAGE 2: Three Factorized Branches inside M4 ---
    # Branch 1 (Top): Regional Species-Pool Prior Phi_pool
    y_b1 = 91.5
    rbox(ax, 40.0, y_b1, 21.0, 9.2, fc="#FFFFFF", ec=STEEL, lw=0.8, r=1.2)
    ax.text(50.5, y_b1 + 4.6, "Drop(0.20) → Lin(128)\nLN · GELU · Drop(0.30)", ha="center", va="center", fontsize=4.8, color=INK)
    rbox(ax, 65.5, y_b1, 18.0, 9.2, fc="#FFFFFF", ec=STEEL, lw=0.8, r=1.2)
    ax.text(74.5, y_b1 + 4.6, "Lin(64) · LN · GELU\n→ Lin(1)", ha="center", va="center", fontsize=4.8, color=INK)
    # Linear skip arc above Branch 1
    ortho_arrow(ax, [(33.5, 96.1), (37.0, 96.1), (37.0, 104.5), (92.5, 104.5), (92.5, 98.1)], color=STEEL, lw=0.72, ls="--")
    ax.text(63.0, 105.5, "Linear skip  W_p x", ha="center", va="bottom", fontsize=4.7, color=STEEL, fontweight="bold")
    arrow(ax, (33.5, 96.1), (40.0, 96.1), color=STEEL, lw=0.85)
    arrow(ax, (61.0, 96.1), (65.5, 96.1), color=STEEL, lw=0.85)
    op_circle(ax, 92.5, 96.1, 2.0, "+", fc="#EEF4FA", ec=STEEL, fs=7.5, color=STEEL)
    arrow(ax, (83.5, 96.1), (90.5, 96.1), color=STEEL, lw=0.85)
    ax.text(87.0, 97.6, r"$\alpha_p$", ha="center", va="bottom", fontsize=5.2, color=STEEL, fontweight="bold")
    ax.text(101.2, 98.2, r"$\hat{\Phi}_{\mathrm{pool}}$", ha="center", va="bottom", fontsize=6.4, color=STEEL, fontweight="bold")

    # Branch 2 (Middle — Highlighted 10-m Macro-Gated Micro-Habitat Branch Psi_10m)
    rbox(ax, 38.0, 47.0, 62.5, 38.2, fc="#F0F8F7", ec=TEAL, lw=0.65, ls=":", r=1.5, zorder=2)
    ax.text(39.6, 84.0, "Macro-gated 10-m micro-habitat encoder (core block)", ha="left", va="top", fontsize=4.9, fontweight="bold", color=TEAL, zorder=3)

    y_b2 = 63.5
    rbox(ax, 40.0, y_b2, 16.5, 10.5, fc="#FFFFFF", ec=TEAL, lw=0.85, r=1.2)
    ax.text(48.25, y_b2 + 5.25, "Drop(0.25)\nLin(246→128)\nLN · GELU", ha="center", va="center", fontsize=4.7, color=INK)
    rbox(ax, 59.5, y_b2, 13.5, 10.5, fc="#DFF2F0", ec=TEAL, lw=0.95, r=1.2)
    ax.text(66.25, y_b2 + 5.25, "ResBlock\n(128-D)\nx + 0.5·f(x)", ha="center", va="center", fontsize=4.8, fontweight="bold", color=TEAL)

    # Gate module below ResBlock
    rbox(ax, 50.5, 48.8, 25.5, 8.2, fc="#FFF8EE", ec=OCHRE, lw=0.85, r=1.2)
    ax.text(63.25, 52.9, "Macro gate: Lin(46→128)\nSigmoid  g = σ(·) ∈ (0,1)", ha="center", va="center", fontsize=4.6, color="#8A5012", fontweight="bold")

    # Hadamard modulation circle
    op_circle(ax, 77.4, 68.75, 2.1, "⊙", fc="#FFF8EE", ec=TEAL, lw=0.95, fs=7.8, color=TEAL)
    ax.text(78.6, 61.5, "0.5 + g", ha="left", va="center", fontsize=4.6, color="#8A5012", fontweight="bold")

    # Micro output MLP
    rbox(ax, 82.0, y_b2, 12.2, 10.5, fc="#FFFFFF", ec=TEAL, lw=0.85, r=1.2)
    ax.text(88.1, y_b2 + 5.25, "LN·GELU\nLin(128→32)\nGELU→1", ha="center", va="center", fontsize=4.5, color=INK)

    # Arrows for Branch 2
    arrow(ax, (33.5, 68.75), (40.0, 68.75), color=TEAL, lw=0.9)
    arrow(ax, (56.5, 68.75), (59.5, 68.75), color=TEAL, lw=0.9)
    arrow(ax, (73.0, 68.75), (75.3, 68.75), color=TEAL, lw=0.9)
    arrow(ax, (79.5, 68.75), (82.0, 68.75), color=TEAL, lw=0.9)
    ortho_arrow(ax, [(33.5, 51.2), (46.5, 51.2), (46.5, 52.9), (50.5, 52.9)], color=OCHRE, lw=0.85)
    ortho_arrow(ax, [(76.0, 52.9), (77.4, 52.9), (77.4, 66.6)], color=OCHRE, lw=0.85)
    # Linear skip above Branch 2 (generous clearance below dotted-box title!)
    ortho_arrow(ax, [(33.5, 76.2), (37.0, 76.2), (37.0, 77.2), (97.5, 77.2), (97.5, 70.8)], color=TEAL, lw=0.72, ls="--")
    ax.text(69.5, 77.8, "Linear skip  W_m x", ha="center", va="bottom", fontsize=4.5, color=TEAL, fontweight="bold")
    op_circle(ax, 97.5, 68.75, 1.9, "+", fc="#E5F4F2", ec=TEAL, fs=7.3, color=TEAL)
    arrow(ax, (94.2, 68.75), (95.6, 68.75), color=TEAL, lw=0.85)
    ax.text(97.5, 61.5, r"$\hat{\Psi}_{10\mathrm{m}}$", ha="center", va="center", fontsize=6.5, color=TEAL, fontweight="bold")

    # Branch 3 (Bottom): CHANS Anthropogenic Penalty Omega_chans
    y_b3 = 31.8
    rbox(ax, 39.2, y_b3, 20.5, 9.2, fc="#FFFFFF", ec=BRICK, lw=0.8, r=1.2)
    ax.text(49.45, y_b3 + 4.6, "Drop(0.15) → Lin(64)\nLN · GELU · Drop(0.30)", ha="center", va="center", fontsize=4.4, color=INK)
    rbox(ax, 62.5, y_b3, 20.5, 9.2, fc="#FDF0EE", ec=BRICK, lw=0.85, r=1.2)
    ax.text(72.75, y_b3 + 4.6, "ResBlock(64)\nLN · GELU → Lin(1)", ha="center", va="center", fontsize=4.7, fontweight="bold", color=BRICK)
    ortho_arrow(ax, [(33.5, 36.4), (36.8, 36.4), (36.8, 43.2), (92.5, 43.2), (92.5, 38.4)], color=BRICK, lw=0.72, ls="--")
    ax.text(63.0, 43.8, "Linear skip  W_c x", ha="center", va="bottom", fontsize=4.5, color=BRICK, fontweight="bold")
    arrow(ax, (33.5, 36.4), (39.2, 36.4), color=BRICK, lw=0.85)
    arrow(ax, (59.7, 36.4), (62.5, 36.4), color=BRICK, lw=0.85)
    op_circle(ax, 92.5, 36.4, 2.0, "+", fc="#FBECE9", ec=BRICK, fs=7.5, color=BRICK)
    arrow(ax, (83.0, 36.4), (90.5, 36.4), color=BRICK, lw=0.85)
    ax.text(86.8, 37.9, r"$\alpha_c$", ha="center", va="bottom", fontsize=5.2, color=BRICK, fontweight="bold")
    ax.text(101.2, 38.4, r"$\hat{\Omega}_{\mathrm{CHANS}}$", ha="center", va="bottom", fontsize=6.1, color=BRICK, fontweight="bold")

    # Additive Structural Composition Node (x=107.5)
    rbox(ax, 102.5, 60.5, 10.5, 16.5, fc=SLATE, ec="none", r=1.5, zorder=5)
    ax.text(107.75, 72.0, r"$\hat{y}$", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white", zorder=6)
    ax.text(107.75, 65.2, "$b_0+\\hat{\\Phi}$\n$+\\hat{\\Psi}-\\hat{\\Omega}$", ha="center", va="center", fontsize=5.2, color="#DCE8EE", linespacing=1.15, zorder=6)
    ortho_arrow(ax, [(94.5, 96.1), (107.75, 96.1), (107.75, 77.0)], color=STEEL, lw=0.85)
    arrow(ax, (99.4, 68.75), (102.5, 68.75), color=TEAL, lw=0.95)
    ortho_arrow(ax, [(94.5, 36.4), (107.75, 36.4), (107.75, 60.5)], color=BRICK, lw=0.85)
    ax.text(109.2, 85.0, "+", fontsize=6.8, fontweight="bold", color=STEEL)
    ax.text(109.2, 52.0, "\u2212", fontsize=7.5, fontweight="bold", color=BRICK)

    # --- STAGE 3 (Right-top): Study-Deconfounded Multi-Objective Loss ---
    rbox(ax, 116.5, 64.0, 40.2, 44.2, fc="#FFFBF6", ec=OCHRE, lw=0.9, r=1.5)
    ax.text(118.2, 106.0, "Study-grouped mini-batch loss", ha="left", va="top", fontsize=6.0, fontweight="bold", color="#9A5815")
    ax.text(118.2, 101.8, "24 complete studies / batch · AdamW", ha="left", va="top", fontsize=4.8, color="#526068")

    loss_items = [
        (91.2, STEEL, "1.0\u00d7  Pooled MSE / \u03c3\u00b2_p", "Macro cross-study calibration"),
        (82.4, TEAL, "1.5\u00d7  Within-study MSE / \u03c3\u00b2_w", "Study-centred residual M_S (y \u2212 \u0233_s)"),
        (73.6, OCHRE, "0.25\u00d7 Pairwise softplus rank", "Weighted w_ij \u00b7 log(1 + e^(\u22123\u0394\u0177_ij))"),
        (65.2, BRICK, "0.20\u00d7 Pool mean supervision", "Aligns study mean \u03a6\u0304_s to \u0233_s"),
    ]
    for ly, lcol, l1, l2 in loss_items:
        rbox(ax, 118.2, ly, 36.8, 7.2, fc="#FFFFFF", ec=lcol, lw=0.65, r=1.0)
        ax.text(119.5, ly + 4.7, l1, ha="left", va="center", fontsize=5.0, fontweight="bold", color=lcol)
        ax.text(119.5, ly + 1.9, l2, ha="left", va="center", fontsize=4.4, color="#4A555C")

    arrow(ax, (113.0, 72.0), (116.5, 72.0), color=SLATE, lw=0.95)

    # --- STAGE 4 (Right-bottom): M5 Hybrid Distillation & Zero-Shot Bypass ---
    rbox(ax, 116.5, 29.0, 40.2, 31.8, fc="#F2F7F6", ec=TEAL, lw=0.9, r=1.5)
    ax.text(118.2, 58.8, "M5 nested hybrid distillation", ha="left", va="top", fontsize=6.0, fontweight="bold", color=TEAL)
    ax.text(118.2, 54.4, "7 inner-CV out-of-fold teachers:", ha="left", va="top", fontsize=4.8, color="#3A4750", fontweight="bold")
    ax.text(118.2, 50.6, "\u2022 1-km CHANS Ridge\n\u2022 10-m Struct Ridge + GBDT (M1)\n\u2022 10-m AlphaEarth Probe (M2)\n\u2022 10-m Full GBDT (M3)\n\u2022 NeuralCHANS (M4) + RS-Only", ha="left", va="top", fontsize=4.5, color="#3A4750", linespacing=1.22)
    rbox(ax, 118.2, 30.2, 36.8, 7.6, fc=TEAL, ec="none", r=1.0)
    ax.text(136.6, 34.0, "Non-negative Ridge (w \u2265 0)\nInner-CV \u03bb \u2208 {0, 0.5, 1.5, 3}", ha="center", va="center", fontsize=4.4, fontweight="bold", color="white", linespacing=1.18)
    ortho_arrow(ax, [(113.0, 66.0), (114.8, 66.0), (114.8, 45.0), (116.5, 45.0)], color=TEAL, lw=0.85)

    # --- BOTTOM FULL-WIDTH STRIP: Dual-Track & Leakage-Isolation Protocol ---
    rbox(ax, 2.5, 3.0, 154.2, 22.5, fc="#F7F9FA", ec="#B8C4CC", lw=0.75, r=1.5)
    ax.text(4.5, 23.4, "d  Strict leakage isolation & satellite-only zero-shot transfer track (PREDICTS \u2192 BioTIME 2.0 >10 km)", ha="left", va="top", fontsize=5.9, fontweight="bold", color=SLATE)

    cards_d = [
        (4.5, 48.0, STEEL, "Outer-fold isolation (5-fold CV)", "CrossStudy (445 studies) & 5\u00b0\u00d75\u00b0 SpatialBlock\n(718 studies): 0 study / block overlap. Scaling,\nPCA & early stopping fit strictly inside train folds."),
        (55.5, 48.0, TEAL, "Satellite-only branch (M4_RSOnly)", "Drops field LU/CHANS branch (\u03a9); retains 1-km\nEarthEnv macro gate + 246-D 10-m ResBlock.\nZero BioTIME records enter training or tuning."),
        (106.5, 48.2, BRICK, "Exact factorized auditability", "Exact reconstruction y\u0302 = b\u2080 + \u03a6\u0302 + \u03a8\u0302 \u2212 \u03a9\u0302\nverified (<1.2\u00d710\u207b\u2076). Cures macro\u2013micro trap\n(log-richness within R\u00b2: \u22120.019 \u2192 +0.0265)."),
    ]
    for cx, cw, ccol, c1, c2 in cards_d:
        rbox(ax, cx, 4.8, cw, 15.2, fc="#FFFFFF", ec=ccol, lw=0.65, r=1.1)
        ax.text(cx + 1.8, 18.2, c1, ha="left", va="top", fontsize=5.2, fontweight="bold", color=ccol)
        ax.text(cx + 1.8, 14.3, c2, ha="left", va="top", fontsize=4.5, color="#3A4750", linespacing=1.22)

    return audit_and_save(fig, "ArchFig_Variant_A")


# =============================================================================
# VARIANT B — NeurIPS / ICML / ICLR Clean Schematic Tensor-Operator Graph
# Pure white TikZ/Illustrator aesthetic, exact [B, D] shapes, zoomed ResBlock inset
# =============================================================================
def arch_variant_b():
    H = 132.0
    fig, ax = make_canvas(W_MM, H)

    INK = "#1B2228"
    BLUE, BLUE_BG = "#1D4E89", "#EAF2FA"
    MINT, MINT_BG = "#126E5D", "#E6F5F1"
    AMB, AMB_BG = "#A35D0A", "#FEF4E6"
    ROSE, ROSE_BG = "#9E2A2B", "#FBECEB"
    GREY_BG = "#F3F5F7"

    # Panel a header
    ax.text(2.5, H - 3.8, "a", fontsize=9.8, fontweight="bold", va="top", ha="left", color=INK)
    ax.text(7.2, H - 4.3, "Computational graph of FactorizedNeuralCHANS (M4) with exact tensor dimensions [B, D]", fontsize=7.0, fontweight="bold", va="top", ha="left", color=INK)

    # --- Top-right Zoomed ResBlock(d) Callout Box (Classic NeurIPS/ICLR Style!) ---
    rbox(ax, 121.0, 92.5, 35.8, 32.5, fc=GREY_BG, ec=INK, lw=0.75, ls="--", r=1.2, zorder=2)
    ax.text(138.9, 123.6, "ResBlock(d)", ha="center", va="top", fontsize=5.8, fontweight="bold", color=INK)
    rb_y = [113.8, 108.0, 102.2, 96.4]
    rb_lbls = ["LN → GELU → Drop(p)", "Linear(d → d)", "LN → GELU → Drop(p)", "Linear(d → d)  × 0.5"]
    for yi, lb in zip(rb_y, rb_lbls):
        rbox(ax, 124.2, yi, 25.0, 4.3, fc="#FFFFFF", ec=INK, lw=0.6, r=0.8, zorder=4)
        ax.text(136.7, yi + 2.15, lb, ha="center", va="center", fontsize=4.5, color=INK, zorder=5)
    for k in range(3):
        arrow(ax, (136.7, rb_y[k]), (136.7, rb_y[k + 1] + 4.3), color=INK, lw=0.65, ms=5.2)
    # Skip connection arrow cleanly below title!
    op_circle(ax, 152.5, 98.55, 1.8, "+", fc="#FFFFFF", ec=INK, lw=0.75, fs=6.8)
    ortho_arrow(ax, [(136.7, 119.8), (152.5, 119.8), (152.5, 100.4)], color=INK, lw=0.65, ms=5.2)
    arrow(ax, (136.7, 119.8), (136.7, 118.1), color=INK, lw=0.65, ms=5.0)
    arrow(ax, (149.2, 98.55), (150.7, 98.55), color=INK, lw=0.65, ms=5.2)
    ax.text(152.5, 95.0, "out", ha="center", va="top", fontsize=4.4, color="#4A545C")

    # --- Left Input Tensors (x=2.5..24.5) ---
    in_specs = [
        (106.5, 12.5, BLUE, BLUE_BG, r"$\mathbf{x}_{\mathrm{pool}}$", "[B, d_p]\nClimate · 1-km\nRescue · Context"),
        (76.5, 16.5, MINT, MINT_BG, r"$\mathbf{x}_{\mathrm{micro}}$", "[B, 246]\ne₁₀, e₁₅₀, Δe (192)\nGeom(14) Struct(40)"),
        (59.0, 11.5, AMB, AMB_BG, r"$\mathbf{x}_{\mathrm{gate}}$", "[B, 46]\n1-km cover &\nrescue kernels"),
        (41.5, 12.5, ROSE, ROSE_BG, r"$\mathbf{x}_{\mathrm{chans}}$", "[B, d_c]\nLand use · GPW\n25-km perc."),
    ]
    for y0, bh, col, bg, sym, desc in in_specs:
        rbox(ax, 2.5, y0, 22.0, bh, fc=bg, ec=col, lw=0.85, r=1.0)
        ax.text(13.5, y0 + bh - 2.4, sym, ha="center", va="top", fontsize=6.8, fontweight="bold", color=col)
        ax.text(13.5, y0 + 1.4, desc, ha="center", va="bottom", fontsize=4.5, color=INK, linespacing=1.15)

    # --- Branch 1 (Top, y_mid=112.75) ---
    rbox(ax, 33.0, 108.5, 22.0, 8.5, fc=BLUE_BG, ec=BLUE, lw=0.75, r=0.9)
    ax.text(44.0, 112.75, "Drop(0.2) → Lin(128)\nLN → GELU → Drop(0.3)", ha="center", va="center", fontsize=4.5, color=INK)
    rbox(ax, 63.0, 108.5, 22.0, 8.5, fc=BLUE_BG, ec=BLUE, lw=0.75, r=0.9)
    ax.text(74.0, 112.75, "Lin(64) → LN → GELU\n→ Linear(64 → 1)", ha="center", va="center", fontsize=4.5, color=INK)
    rbox(ax, 90.0, 110.2, 8.5, 5.1, fc="#FFFFFF", ec=BLUE, lw=0.7, r=0.7)
    ax.text(94.25, 112.75, r"$\times\,\alpha_p$", ha="center", va="center", fontsize=5.3, fontweight="bold", color=BLUE)
    op_circle(ax, 103.5, 112.75, 2.0, "+", fc="#FFFFFF", ec=BLUE, lw=0.85, fs=7.5, color=BLUE)

    arrow(ax, (24.5, 112.75), (33.0, 112.75), color=BLUE)
    arrow(ax, (55.0, 112.75), (63.0, 112.75), color=BLUE)
    ax.text(59.0, 114.0, "[B,128]", ha="center", va="bottom", fontsize=4.3, color=BLUE)
    arrow(ax, (85.0, 112.75), (90.0, 112.75), color=BLUE)
    arrow(ax, (98.5, 112.75), (101.5, 112.75), color=BLUE)
    ortho_arrow(ax, [(24.5, 116.5), (28.0, 116.5), (28.0, 121.0), (103.5, 121.0), (103.5, 114.8)], color=BLUE, lw=0.72, ls="--")
    ax.text(65.0, 121.7, "Residual linear skip: Linear(d_p → 1)", ha="center", va="bottom", fontsize=4.5, color=BLUE)

    # --- Branch 2 (Middle, y_mid=84.75, gated by x_gate at y_mid=64.75) ---
    rbox(ax, 33.0, 80.0, 19.5, 9.5, fc=MINT_BG, ec=MINT, lw=0.8, r=0.9)
    ax.text(42.75, 84.75, "Drop(0.25)\nLin(246 → 128)\nLN → GELU", ha="center", va="center", fontsize=4.5, color=INK)
    rbox(ax, 58.0, 80.5, 14.5, 8.5, fc="#CDECE4", ec=MINT, lw=0.95, r=0.9)
    ax.text(65.25, 84.75, "ResBlock\n(d = 128)", ha="center", va="center", fontsize=5.0, fontweight="bold", color=MINT)

    # Gate box on lower sub-rail
    rbox(ax, 42.0, 60.5, 25.0, 8.5, fc=AMB_BG, ec=AMB, lw=0.8, r=0.9)
    ax.text(54.5, 64.75, "Linear(46 → 128)\nSigmoid  g = σ(·)", ha="center", va="center", fontsize=4.7, fontweight="bold", color=AMB)
    rbox(ax, 70.5, 62.0, 10.0, 5.5, fc="#FFFFFF", ec=AMB, lw=0.75, r=0.8)
    ax.text(75.5, 64.75, "0.5 + g", ha="center", va="center", fontsize=4.9, fontweight="bold", color=AMB)

    op_circle(ax, 78.0, 84.75, 2.1, "⊙", fc=AMB_BG, ec=MINT, lw=0.9, fs=7.8, color=MINT)
    rbox(ax, 83.5, 80.0, 16.0, 9.5, fc=MINT_BG, ec=MINT, lw=0.8, r=0.9)
    ax.text(91.5, 84.75, "LN → GELU\nLin(128→32)\nGELU→Lin(1)", ha="center", va="center", fontsize=4.4, color=INK)
    rbox(ax, 102.5, 82.2, 8.5, 5.1, fc="#FFFFFF", ec=MINT, lw=0.7, r=0.7)
    ax.text(106.75, 84.75, r"$\times\,\alpha_m$", ha="center", va="center", fontsize=5.2, fontweight="bold", color=MINT)
    op_circle(ax, 115.5, 84.75, 2.0, "+", fc="#FFFFFF", ec=MINT, lw=0.85, fs=7.5, color=MINT)

    arrow(ax, (24.5, 84.75), (33.0, 84.75), color=MINT)
    arrow(ax, (52.5, 84.75), (58.0, 84.75), color=MINT)
    ax.text(55.2, 86.0, "[B,128]", ha="center", va="bottom", fontsize=4.2, color=MINT)
    arrow(ax, (72.5, 84.75), (75.9, 84.75), color=MINT)
    arrow(ax, (80.1, 84.75), (83.5, 84.75), color=MINT)
    arrow(ax, (99.5, 84.75), (102.5, 84.75), color=MINT)
    arrow(ax, (111.0, 84.75), (113.5, 84.75), color=MINT)
    arrow(ax, (24.5, 64.75), (42.0, 64.75), color=AMB)
    arrow(ax, (67.0, 64.75), (70.5, 64.75), color=AMB)
    ortho_arrow(ax, [(78.0, 67.5), (78.0, 82.6)], color=AMB)
    ax.text(83.2, 73.5, "[B,128]\ngated", ha="left", va="center", fontsize=4.2, color=AMB)
    ortho_arrow(ax, [(24.5, 90.0), (28.0, 90.0), (28.0, 94.5), (115.5, 94.5), (115.5, 86.8)], color=MINT, lw=0.72, ls="--")
    ax.text(72.0, 95.3, "Residual linear skip: Linear(246 → 1)", ha="center", va="bottom", fontsize=4.5, color=MINT)

    # --- Branch 3 (Bottom, y_mid=47.75) ---
    rbox(ax, 33.0, 43.5, 22.0, 8.5, fc=ROSE_BG, ec=ROSE, lw=0.75, r=0.9)
    ax.text(44.0, 47.75, "Drop(0.15) → Lin(64)\nLN → GELU → Drop(0.3)", ha="center", va="center", fontsize=4.5, color=INK)
    rbox(ax, 61.0, 43.5, 13.5, 8.5, fc="#F6D5D4", ec=ROSE, lw=0.9, r=0.9)
    ax.text(67.75, 47.75, "ResBlock\n(d = 64)", ha="center", va="center", fontsize=4.9, fontweight="bold", color=ROSE)
    rbox(ax, 78.5, 43.5, 13.5, 8.5, fc=ROSE_BG, ec=ROSE, lw=0.75, r=0.9)
    ax.text(85.25, 47.75, "LN → GELU\nLin(64 → 1)", ha="center", va="center", fontsize=4.5, color=INK)
    rbox(ax, 95.0, 45.2, 8.2, 5.1, fc="#FFFFFF", ec=ROSE, lw=0.7, r=0.7)
    ax.text(99.1, 47.75, r"$\times\,\alpha_c$", ha="center", va="center", fontsize=5.2, fontweight="bold", color=ROSE)
    op_circle(ax, 107.8, 47.75, 2.0, "+", fc="#FFFFFF", ec=ROSE, lw=0.85, fs=7.5, color=ROSE)

    arrow(ax, (24.5, 47.75), (33.0, 47.75), color=ROSE)
    arrow(ax, (55.0, 47.75), (61.0, 47.75), color=ROSE)
    ax.text(58.0, 49.0, "[B,64]", ha="center", va="bottom", fontsize=4.2, color=ROSE)
    arrow(ax, (74.5, 47.75), (78.5, 47.75), color=ROSE)
    arrow(ax, (92.0, 47.75), (95.0, 47.75), color=ROSE)
    arrow(ax, (103.2, 47.75), (105.8, 47.75), color=ROSE)
    ortho_arrow(ax, [(24.5, 51.2), (28.0, 51.2), (28.0, 55.2), (107.8, 55.2), (107.8, 49.8)], color=ROSE, lw=0.72, ls="--")
    ax.text(68.0, 55.9, "Residual linear skip: Linear(d_c → 1)", ha="center", va="bottom", fontsize=4.5, color=ROSE)

    # --- Final Structural Output Composition Node (x=135, y=67.5) ---
    rbox(ax, 127.0, 60.5, 29.5, 19.5, fc="#FFFFFF", ec=INK, lw=1.05, r=1.4)
    ax.text(141.75, 76.2, "Structural Output", ha="center", va="center", fontsize=5.8, fontweight="bold", color=INK)
    ax.text(141.75, 70.0, r"$\hat{y} = b_0 + \hat{\Phi} + \hat{\Psi} - \hat{\Omega}$", ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK)
    ax.text(141.75, 63.8, "[B, 1] · exact additive\nfactor decomposition", ha="center", va="center", fontsize=4.6, color="#4A545C")

    ortho_arrow(ax, [(105.5, 112.75), (118.5, 112.75), (118.5, 76.0), (127.0, 76.0)], color=BLUE, lw=0.85)
    ax.text(114.2, 113.8, r"$+\hat{\Phi}$", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=BLUE)
    ortho_arrow(ax, [(117.5, 84.75), (122.0, 84.75), (122.0, 70.2), (127.0, 70.2)], color=MINT, lw=0.95)
    ax.text(122.0, 86.2, r"$+\hat{\Psi}$", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=MINT)
    ortho_arrow(ax, [(109.8, 47.75), (141.75, 47.75), (141.75, 60.5)], color=ROSE, lw=0.85)
    ax.text(133.0, 49.0, r"$-\hat{\Omega}$", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=ROSE)

    # --- Horizontal Divider ---
    ax.plot([2.5, 156.7], [38.0, 38.0], color="#CFD6DC", lw=0.65, ls="-")

    # --- Panel b (Bottom-left): Study-Deconfounded Loss Decomposition ---
    ax.text(2.5, 35.8, "b", fontsize=9.8, fontweight="bold", va="top", ha="left", color=INK)
    ax.text(7.2, 35.3, "Study-deconfounded loss (24 studies / batch)", fontsize=6.5, fontweight="bold", va="top", ha="left", color=INK)
    rbox(ax, 2.5, 3.0, 74.5, 27.5, fc=GREY_BG, ec="#8C969E", lw=0.7, r=1.2)
    ax.text(39.75, 27.0, r"$\mathcal{L} = \frac{\mathrm{MSE}_{\mathrm{pool}}}{\sigma_p^2} + 1.5\frac{\mathrm{MSE}(M_S\hat{y}, M_S y)}{\sigma_w^2} + 0.25\,\mathcal{L}_{\mathrm{rank}} + 0.20\frac{\mathrm{MSE}(\bar{\Phi}_s, \bar{y}_s)}{\sigma_p^2}$", ha="center", va="center", fontsize=5.8, color=INK)
    b_chips = [
        (4.5, 22.5, BLUE_BG, BLUE, "Study centering M_S", "Subtracts per-study mean\ninside every mini-batch"),
        (28.5, 22.5, MINT_BG, MINT, "Pairwise softplus rank", "Within-study pairs dy > 0\nw_ij · softplus(−3 Δŷ_ij)"),
        (52.5, 22.5, AMB_BG, AMB, "Regularization & CV", "AdamW (lr 1.2e−3, wd 0.04)\n5-fold inner CV × 3 seeds"),
    ]
    for bx, bw, bbg, bcol, bt1, bt2 in b_chips:
        rbox(ax, bx, 5.2, bw, 16.0, fc=bbg, ec=bcol, lw=0.65, r=0.9)
        ax.text(bx + bw / 2, 18.8, bt1, ha="center", va="top", fontsize=4.9, fontweight="bold", color=bcol)
        ax.text(bx + bw / 2, 13.8, bt2, ha="center", va="top", fontsize=4.3, color=INK, linespacing=1.22)

    # --- Panel c (Bottom-right): Outer-Fold-Isolated M5 Distillation & Zero-Shot ---
    ax.text(80.5, 35.8, "c", fontsize=9.8, fontweight="bold", va="top", ha="left", color=INK)
    ax.text(85.2, 35.3, "Nested hybrid distillation (M5) & zero-shot RS track", fontsize=6.5, fontweight="bold", va="top", ha="left", color=INK)
    rbox(ax, 80.5, 3.0, 76.2, 27.5, fc="#FFFFFF", ec="#8C969E", lw=0.7, r=1.2)
    teachers = [
        ("1-km CHANS Ridge", BLUE_BG, BLUE),
        ("M1: 10-m Struct Ridge & GBDT", BLUE_BG, BLUE),
        ("M2: 10-m AlphaEarth Probe", MINT_BG, MINT),
        ("M3: 10-m Full PCA GBDT", MINT_BG, MINT),
        ("M4_RSOnly (Zero-shot BioTIME)", AMB_BG, AMB),
        ("M4: Factorized NeuralCHANS", ROSE_BG, ROSE),
    ]
    for idx, (tl, tbg, tcol) in enumerate(teachers):
        ty = 25.0 - idx * 3.85
        rbox(ax, 82.5, ty, 36.0, 3.3, fc=tbg, ec=tcol, lw=0.55, r=0.6)
        ax.text(83.8, ty + 1.65, tl, ha="left", va="center", fontsize=4.4, fontweight="bold", color=tcol)
        arrow(ax, (118.5, ty + 1.65), (125.0, 16.5), color=tcol, lw=0.55, ms=4.5)
    rbox(ax, 125.0, 7.5, 29.5, 18.0, fc=INK, ec="none", r=1.2)
    ax.text(139.75, 22.0, "M5 Hybrid Fusion", ha="center", va="center", fontsize=5.6, fontweight="bold", color="white")
    ax.text(139.75, 15.2, "Constrained NNLS\nw ≥ 0  (Ridge reg.)\nInner-CV λ ∈ {0, .5, 1.5, 3}\n0 outer-fold leakage", ha="center", va="center", fontsize=4.4, color="#D8E4EA", linespacing=1.25)

    return audit_and_save(fig, "ArchFig_Variant_B")


# =============================================================================
# VARIANT C — Nature Methods / Science Dual-Track Modular Blueprint
# 3 clean horizontal tiers: (a) Dual-Track Full vs Zero-Shot RS, (b) Mini-Batch Loss, (c) M5 Distillation
# =============================================================================
def arch_variant_c():
    H = 142.0
    fig, ax = make_canvas(W_MM, H)

    MARINE, CYAN, CORAL, AMBER, SLATE = "#00364E", "#0088A8", "#C8553D", "#C97A2B", "#4A5862"
    INK = "#1E262C"

    def hdr(y_top, tag, title):
        sbox(ax, 2.5, y_top - 5.5, 154.2, 5.5, fc="#F1F3F5", ec="none", zorder=1)
        ax.text(4.2, y_top - 2.75, tag, ha="left", va="center", fontsize=9.0, fontweight="bold", color=INK)
        ax.text(9.5, y_top - 2.75, title, ha="left", va="center", fontsize=6.7, fontweight="bold", color=MARINE)

    # =================== TIER A: DUAL-TRACK NEURAL ARCHITECTURE ===================
    hdr(H - 2.0, "a", "Dual-track neural architecture: space-borne core (zero-shot transfer) + CHANS ecological branches")

    # Space-borne shared core highlight box
    rbox(ax, 2.5, 96.5, 154.2, 35.5, fc="#F3F9FB", ec=CYAN, lw=0.85, ls="-", r=1.5, zorder=1)
    ax.text(4.5, 130.4, "SPACE-BORNE CORE TRACK (shared by M4 & zero-shot M4_RSOnly — zero field land-use labels required)", ha="left", va="top", fontsize=5.1, fontweight="bold", color=CYAN)

    # Space-borne inputs -> encoders -> gating -> Psi_10m
    rbox(ax, 4.5, 113.5, 31.0, 13.0, fc="#FFFFFF", ec=MARINE, lw=0.8, r=1.1)
    ax.text(20.0, 124.4, "10-m Multi-Modal Tensor", ha="center", va="top", fontsize=5.1, fontweight="bold", color=MARINE)
    ax.text(20.0, 119.6, "AlphaEarth e₁₀, e₁₅₀, Δe (192)\nGeom/drift (14) · Canopy/WC (40)\nTotal: 246 dimensions", ha="center", va="top", fontsize=4.3, color=INK, linespacing=1.18)

    rbox(ax, 4.5, 98.5, 31.0, 11.5, fc="#FFFFFF", ec=AMBER, lw=0.8, r=1.1)
    ax.text(20.0, 108.2, "1-km EarthEnv Macro Context", ha="center", va="top", fontsize=4.9, fontweight="bold", color=AMBER)
    ax.text(20.0, 103.5, "Multi-radius cover (1–50 km) &\n2–30 km rescue kernels (46-D)", ha="center", va="top", fontsize=4.3, color=INK, linespacing=1.15)

    rbox(ax, 41.5, 115.0, 21.5, 10.0, fc="#FFFFFF", ec=MARINE, lw=0.8, r=1.1)
    ax.text(52.25, 120.0, "Micro Stem\nDrop(0.25)→Lin(128)\nLN · GELU", ha="center", va="center", fontsize=4.6, color=INK)
    rbox(ax, 68.5, 115.0, 21.0, 10.0, fc=MARINE, ec="none", r=1.1)
    ax.text(79.0, 120.0, "ResBlock (128-D)\nPre-LN · GELU\nh + 0.5·MLP(h)", ha="center", va="center", fontsize=4.7, fontweight="bold", color="white")

    rbox(ax, 53.0, 99.5, 30.0, 9.5, fc="#FFF8EE", ec=AMBER, lw=0.85, r=1.1)
    ax.text(68.0, 104.25, "1-km Macro Sigmoid Gate\nLinear(46→128) → σ(·) + 0.5", ha="center", va="center", fontsize=4.6, fontweight="bold", color=AMBER)

    op_circle(ax, 96.5, 120.0, 2.3, "⊙", fc="#FFF8EE", ec=MARINE, lw=0.95, fs=8.0, color=MARINE)
    rbox(ax, 104.0, 115.0, 22.0, 10.0, fc="#FFFFFF", ec=CYAN, lw=0.85, r=1.1)
    ax.text(115.0, 120.0, "Micro Head + Skip\nLN·GELU→Lin(32→1)\n+ Linear skip W_m x", ha="center", va="center", fontsize=4.4, color=INK)

    rbox(ax, 132.5, 101.0, 22.0, 24.5, fc="#FFFFFF", ec=CYAN, lw=0.95, r=1.2)
    ax.text(143.5, 122.5, "RS-Only Output", ha="center", va="top", fontsize=5.2, fontweight="bold", color=CYAN)
    ax.text(143.5, 116.5, r"$\hat{y}_{\mathrm{RS}} = b_0 + \hat{\Phi}_{1\mathrm{km}} + \hat{\Psi}_{10\mathrm{m}}$", ha="center", va="center", fontsize=5.1, fontweight="bold", color=INK)
    ax.text(143.5, 109.5, "Transfers zero-shot\nPREDICTS → BioTIME 2.0\n(>10 km disjoint)", ha="center", va="top", fontsize=4.2, color=SLATE, linespacing=1.18)

    arrow(ax, (35.5, 120.0), (41.5, 120.0), color=MARINE)
    arrow(ax, (63.0, 120.0), (68.5, 120.0), color=MARINE)
    arrow(ax, (89.5, 120.0), (94.2, 120.0), color=MARINE)
    arrow(ax, (98.8, 120.0), (104.0, 120.0), color=MARINE)
    arrow(ax, (126.0, 120.0), (132.5, 120.0), color=CYAN)
    arrow(ax, (35.5, 104.25), (53.0, 104.25), color=AMBER)
    ortho_arrow(ax, [(83.0, 104.25), (96.5, 104.25), (96.5, 117.7)], color=AMBER)

    # Full CHANS Ecological Track below Space-borne Core (y=70.5..93.5)
    rbox(ax, 2.5, 70.5, 154.2, 23.0, fc="#FDF8F7", ec=CORAL, lw=0.85, r=1.5, zorder=1)
    ax.text(4.5, 92.0, "COUPLED HUMAN–NATURAL TRACK (added in full M4 NeuralCHANS)", ha="left", va="top", fontsize=5.1, fontweight="bold", color=CORAL)

    rbox(ax, 4.5, 72.8, 45.5, 15.0, fc="#FFFFFF", ec=MARINE, lw=0.75, r=1.1)
    ax.text(27.25, 86.0, "Branch 1: Regional Pool Prior (Φ̂_pool)", ha="center", va="top", fontsize=4.8, fontweight="bold", color=MARINE)
    ax.text(27.25, 81.0, "Climate + 1-km rescue + Biome/Realm/Taxon\nLin(128)→LN/GELU→Lin(64)→Lin(1)  +  W_p x", ha="center", va="top", fontsize=4.3, color=INK, linespacing=1.2)

    rbox(ax, 54.0, 72.8, 47.0, 15.0, fc="#FFFFFF", ec=CORAL, lw=0.75, r=1.1)
    ax.text(77.5, 86.0, "Branch 3: CHANS Penalty (−Ω̂_CHANS)", ha="center", va="top", fontsize=4.8, fontweight="bold", color=CORAL)
    ax.text(77.5, 81.0, "Field land use + GPW 2000–20 velocity + 25-km perc.\nLin(64)→ResBlock(64)→Lin(1)  +  W_c x", ha="center", va="top", fontsize=4.3, color=INK, linespacing=1.2)

    rbox(ax, 107.0, 72.8, 47.5, 15.0, fc=MARINE, ec="none", r=1.2)
    ax.text(130.75, 85.5, "Full M4 Additive Synthesis", ha="center", va="top", fontsize=5.4, fontweight="bold", color="white")
    ax.text(130.75, 79.8, r"$\hat{y} = b_0 + \hat{\Phi}_{\mathrm{pool}} + \hat{\Psi}_{10\mathrm{m}} - \hat{\Omega}_{\mathrm{CHANS}}$", ha="center", va="center", fontsize=6.0, fontweight="bold", color="#BCE8F2")
    ax.text(130.75, 74.6, "Exact factor auditable (<1.2×10⁻⁶ error)", ha="center", va="center", fontsize=4.4, color="#DCE8EE")

    arrow(ax, (115.0, 115.0), (115.0, 87.8), color=CYAN, lw=0.85, ls="--")
    ax.text(116.5, 95.0, r"$+\hat{\Psi}_{10\mathrm{m}}$", ha="left", va="center", fontsize=5.0, fontweight="bold", color=CYAN)
    ortho_arrow(ax, [(50.0, 76.0), (51.8, 76.0), (51.8, 71.4), (104.5, 71.4), (104.5, 77.5), (107.0, 77.5)], color=MARINE, lw=0.8)
    arrow(ax, (101.0, 80.3), (107.0, 80.3), color=CORAL, lw=0.85)

    # =================== TIER B: STUDY-GROUPED MINI-BATCH LOSS ===================
    hdr(66.5, "b", "Study-grouped mini-batch optimization curing the macro–micro prediction trap (24 complete studies / batch)")

    # Mini-batch schematic on left
    rbox(ax, 2.5, 40.5, 42.0, 18.5, fc="#FFFFFF", ec=SLATE, lw=0.75, r=1.2)
    ax.text(23.5, 57.3, "Complete Study Mini-Batch (24 studies)", ha="center", va="top", fontsize=5.1, fontweight="bold", color=MARINE)
    # 4 colored study blocks
    bcols = [MARINE, CYAN, AMBER, CORAL]
    blbls = ["Study 1\n(n₁ sites)", "Study 2\n(n₂ sites)", "...", "Study 24\n(n₂₄ sites)"]
    for bi, (bc, bl) in enumerate(zip(bcols, blbls)):
        bx = 4.2 + bi * 9.8
        rbox(ax, bx, 46.5, 8.8, 7.8, fc=bc if bi != 2 else "#E9EEF2", ec="none", r=0.8, alpha=0.88)
        ax.text(bx + 4.4, 50.4, bl, ha="center", va="center", fontsize=4.3, fontweight="bold", color="white" if bi != 2 else SLATE)
    ax.text(23.5, 42.6, "AdamW (lr 1.2e−3, wd 0.04) · CosineAnnealing\n5-fold inner study-CV early stopping × 3 seeds", ha="center", va="center", fontsize=4.3, color=SLATE, linespacing=1.18)

    # 4 weighted loss blocks on right
    l_cards = [
        (48.5, 25.5, MARINE, "#EEF4F8", "1.0\u00d7 Pooled MSE", r"$\mathrm{MSE}(\hat{y}, y) / \sigma_p^2$", "Cross-study scale"),
        (76.0, 26.5, CYAN, "#EAF6F9", "1.5\u00d7 Within-Study MSE", r"$\mathrm{MSE}(M_S\hat{y}, M_S y) / \sigma_w^2$", "Local site contrast"),
        (104.5, 26.5, AMBER, "#FEF6EB", "0.25\u00d7 Pairwise Rank", r"$w_{ij}\mathrm{softplus}(-3\Delta\hat{y}_{ij})$", "Within-study ordering"),
        (133.0, 23.7, CORAL, "#FCF0EE", "0.20\u00d7 Pool Aux", r"$\mathrm{MSE}(\bar{\Phi}_s, \bar{y}_s)/\sigma_p^2$", "Pool identifiability"),
    ]
    arrow(ax, (44.5, 49.8), (48.5, 49.8), color=MARINE, lw=0.9)
    for lx, lw_c, lc, lbg, lt1, lt2, lt3 in l_cards:
        rbox(ax, lx, 40.5, lw_c, 18.5, fc=lbg, ec=lc, lw=0.75, r=1.1)
        ax.text(lx + lw_c / 2, 57.2, lt1, ha="center", va="top", fontsize=5.0, fontweight="bold", color=lc)
        ax.text(lx + lw_c / 2, 49.8, lt2, ha="center", va="center", fontsize=4.8, color=INK)
        ax.text(lx + lw_c / 2, 42.6, lt3, ha="center", va="center", fontsize=4.3, color=SLATE)

    # =================== TIER C: M5 HYBRID DISTILLATION FUNNEL ===================
    hdr(36.5, "c", "Strictly outer-fold-isolated M5 hybrid distillation & multi-regime evaluation")

    fam_specs = [
        (2.5, 24.5, MARINE, "1-km CHANS\nLinear Teacher", "Study-deconfounded\nRidge (1-km CHANS)"),
        (29.0, 26.0, CYAN, "10-m Physical\nStructure (M1)", "Canopy + WorldCover\nRidge & LightGBM"),
        (57.0, 27.0, AMBER, "10-m Foundation\nProbe & GBDT", "AlphaEarth M2 probe\n+ Full PCA GBDT (M3)"),
        (86.0, 25.5, CORAL, "10-m Deep\nNeural Teachers", "Factorized M4 +\nSatellite-only M4_RS"),
    ]
    for fx, fw, fcol, ft1, ft2 in fam_specs:
        rbox(ax, fx, 12.5, fw, 16.5, fc="#FFFFFF", ec=fcol, lw=0.8, r=1.1)
        ax.text(fx + fw / 2, 27.2, ft1, ha="center", va="top", fontsize=4.9, fontweight="bold", color=fcol, linespacing=1.12)
        ax.text(fx + fw / 2, 18.8, ft2, ha="center", va="top", fontsize=4.3, color=SLATE, linespacing=1.15)
        ortho_arrow(ax, [(fx + fw / 2, 12.5), (fx + fw / 2, 8.2), (116.5, 8.2)], color=fcol, lw=0.72, ms=5.5)

    rbox(ax, 116.5, 4.0, 40.2, 25.0, fc=MARINE, ec="none", r=1.4)
    ax.text(136.6, 26.8, "M5 Hybrid Distillation", ha="center", va="top", fontsize=5.8, fontweight="bold", color="white")
    ax.text(136.6, 21.8, "Constrained NNLS (w \u2265 0, Ridge)\nInner 5-fold study CV selects \u03bb\n\u03bb \u2208 {0, 0.5, 1.5, 3.0}", ha="center", va="top", fontsize=4.5, color="#D8ECF2", linespacing=1.22)
    rbox(ax, 118.5, 5.8, 36.2, 7.2, fc="#0F526B", ec="#45A3BD", lw=0.6, r=0.9)
    ax.text(136.6, 9.4, "Evaluated strictly out-of-folrelative_workspace_path · SpatialBlock · BioTIME >10km", ha="center", va="center", fontsize=4.2, fontweight="bold", color="#FFFFFF", linespacing=1.2)
    ax.text(56.0, 4.8, "7 inner-CV out-of-fold prediction streams (outer test studies never touched during scaling, PCA, early stopping or fusion)", ha="center", va="center", fontsize=4.6, color=SLATE, style="italic")

    return audit_and_save(fig, "ArchFig_Variant_C")


def main():
    audits = {
        "ArchFig_Variant_A": arch_variant_a(),
        "ArchFig_Variant_B": arch_variant_b(),
        "ArchFig_Variant_C": arch_variant_c(),
    }
    (OUT_DIR / "audit_arch_3_variants.json").write_text(json.dumps(audits, indent=2), encoding="utf-8")
    print(json.dumps(audits, indent=2))
    print("ALL 3 ARCHITECTURE VARIANTS PASSED 159.2 mm PURE-VECTOR 0-BITMAP 0-LEAK AUDIT!")


if __name__ == "__main__":
    main()
