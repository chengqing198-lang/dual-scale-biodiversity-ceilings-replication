"""Print dimensions, typography and export settings for the five Line 10 plates."""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parent.parent / "paper10_local_biodiversity_metacommunity_distillation"
ASSET_DIR = ROOT / "manuscript" / "assets"
T1 = ROOT / "results" / "tables"
T2 = ROOT / "phase2_10m_embeddings" / "results" / "tables"
OUT = BASE / "figures"
# Keep even first-run font caches within the authorized workspace.
os.environ["MPLCONFIGDIR"] = str(OUT / ".mpl-cache")
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

WIDTH_MM = 159.20
FONT = "Times New Roman"
INK = "#2B3236"
LAND = "#EFECE4"
SEA = "#C5DDF0"
TICK = 7.0
LABEL = 7.7
TITLE = 8.8
TAG = 11.0
DATA_LW = 1.25
AXIS_LW = 0.75
GRID_LW = 0.45
STEMS = {
    "fig1": "Fig1_Global_Mollweide_StateSpace",
    "fig2": "Fig2_MultiScale_Spatial_Mechanism_Ceiling",
    "fig3": "Fig3_Metacommunity_Percolation_Reversal",
    "fig4": "Fig4_10m_Distillation_Falsification_BioTIME",
    "arch": "ExtendedDataFig1_NeuralCHANS_Distillation_Architecture",
}

def canvas(height_mm):
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "pdf.use14corefonts": False, "font.family": "serif", "font.serif": [FONT],
        "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic",
        "mathtext.bf": FONT + ":bold", "mathtext.fallback": None,
        "font.size": TICK, "axes.labelsize": LABEL, "axes.titlesize": TITLE,
        "axes.titleweight": "bold", "xtick.labelsize": TICK, "ytick.labelsize": TICK,
        "legend.fontsize": LABEL, "axes.linewidth": AXIS_LW, "axes.edgecolor": INK,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": AXIS_LW, "ytick.major.width": AXIS_LW,
        "grid.linewidth": GRID_LW, "lines.linewidth": DATA_LW,
        "legend.frameon": False, "savefig.facecolor": "white", "figure.facecolor": "white",
    })
    return plt.figure(figsize=(WIDTH_MM / 25.4, height_mm / 25.4))

def header(fig, x, y, tag, title):
    fig.text(x, y, tag, fontsize=TAG, weight="bold", va="baseline")
    fig.text(x + 0.030, y, title, fontsize=TITLE, weight="bold", va="baseline")

def style_classic(ax, hide_top=True, hide_right=True, hgrid=False, vgrid=False):
    ax.spines["top"].set_visible(not hide_top)
    ax.spines["right"].set_visible(not hide_right)
    ax.set_axisbelow(True)
    if hgrid or vgrid:
        ax.grid(axis="both" if hgrid and vgrid else ("y" if hgrid else "x"),
                color="#DFE4E7", linewidth=GRID_LW, linestyle="--")

def threshold_labels():
    hinge = pd.read_csv(T2 / "phase2_percolation_10m_vs_1km.csv")
    valid = pd.read_csv(ROOT / "v1_2_methodological_hardening/tables/Table_S11_OOF_Frozen_Percolation_Threshold_Validation.csv")
    selected = hinge.loc[hinge.habitat_metric.eq("wc_nat_500m"), "best_H_star"]
    scores = valid.Delta_within_R2_OOF.dropna()
    assert len(selected) == 3 and selected.eq(0.25).all()
    assert len(scores) == 18 and scores.le(0).all()
    return f"In-sample H* = {selected.iloc[0]:.0%}", "OOF ΔR² ≤ 0"

def finish(fig, key):
    path = OUT / STEMS[key]
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=600)
    plt.close(fig)

