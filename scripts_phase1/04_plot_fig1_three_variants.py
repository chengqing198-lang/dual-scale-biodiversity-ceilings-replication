"""Render Fig. 1 from the frozen pilot tables. Run with Matplotlib, NumPy and Poppler.

The layout coordinates below are printer's points measured from the upper-left
corner of a fixed page. All scientific coordinates and intervals are in data units.
"""

import csv
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
OUT = ROOT / "figure_candidates"
WIDTH_MM, HEIGHT_MM = 159.2, 151.8
W, H = np.array([WIDTH_MM, HEIGHT_MM]) * 72 / 25.4
INK, SECONDARY, GUIDE = "#20262C", "#46505A", "#ECEFF3"
MODELS = {
    "B5_TheoryFactorized_CHANS_Distillation": "B5: Theory-factorized CHANS",
    "B3_NaiveBuffer_GBDT": "B3: Naive buffer GBDT",
    "B2_StaticLocal_GBDT": "B2: Static local GBDT",
    "B4_Metacommunity_RescueKernel": "B4: Metacommunity kernel",
    "B1_GLOBIO_PREDICTS_LMM": "B1: GLOBIO/PREDICTS LMM",
    "Nystrom_SBM": "Nyström 2026 SBM",
    "Nystrom_BRM": "Nyström 2026 BRM",
    "Nystrom_BTM": "Nyström 2026 BTM",
}
STRATA = {"All": "Global", "Tropical": "Tropical", "Non-tropical": "Non-tropical"}
HABITATS = ("below", "above")
EFFECTS = ("expansion", "intensification")
RICHNESS = "Scaled_Species_richness"
GIANT, EDGE = "percolation_giant_25km", "edge_density_25km"
ZERO = dict(color="#42484C", lw=0.8, ls=(0, (3, 2.3)), zorder=1.3)


@dataclass(frozen=True)
class Palette:
    pooled: str
    local: str
    giant: str
    edge: str
    expansion: str
    intensive: str


# Variant B draws on the steelblue/cadetblue and natural/modified palettes
# documented in figure_candidates/STYLE_PROVENANCE.md.
PALETTES = {
    "A": Palette("#1F3A5F", "#8C2D3E", "#1F3A5F", "#8C2D3E", "#1F3A5F", "#8C2D3E"),
    "B": Palette("#3B6E9C", "#8A5A86", "#1F7A70", "#C45A3B", "#3B6E9C", "#C45A3B"),
    "C": Palette("#374A53", "#956037", "#426E54", "#8A5A36", "#374A53", "#956037"),
}


def rows(table, **filters):
    with (TABLES / (table + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return [r for r in csv.DictReader(stream) if all(r[k] == v for k, v in filters.items())]


def unique_index(records, *keys):
    index = {}
    for row in records:
        key = tuple(row[k] for k in keys)
        if key in index:
            raise ValueError(f"Duplicate rows for {keys} = {key}")
        index[key] = row
    return index


def values(records, field):
    return np.array([float(row[field]) for row in records])


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass
class Data:
    benchmark: list
    curves: dict
    breakpoint: float
    scaled_breakpoint: float
    slope_ratios: list
    landscape_n: int
    landscape_studies: int
    crop: dict
    cut: float
    peak_bin: tuple


def load_data():
    target = dict(regime="CrossStudy_NEE2026", target="Scaled_Geometric_mean_abundance")
    benchmark = unique_index(rows("five_baseline_benchmark_summary", **target), "model")
    benchmark = [benchmark[(key,)] for key in MODELS]
    require(len({(r["n_sites"], r["n_studies"]) for r in benchmark}) == 1,
            "Benchmark sample sizes differ between models")
    pool = float(benchmark[0]["pooled_R2"])
    pairs = unique_index(rows("paired_significance_tests", model=benchmark[0]["model"],
                              metric="pooled_R2", **target), "comparator")
    for r in benchmark[1:]:
        delta = float(pairs[(r["model"],)]["B5_minus_comparator"])
        require(np.isclose(pool - float(r["pooled_R2"]), delta), "Benchmark comparison mismatch")

    curve_rows = rows("percolation_curve_bins")
    curves = {}
    for metric in (GIANT, EDGE):
        bins = sorted((r for r in curve_rows if r["metric"] == metric), key=lambda r: float(r["h_low"]))
        require(len(bins) == 20 and np.allclose(values(bins, "h_low"), np.arange(20) / 20)
                and np.allclose(values(bins, "h_high"), np.arange(1, 21) / 20), f"Incomplete {metric} bins")
        curves[metric] = bins
    peak = max(curves[EDGE], key=lambda r: float(r["mean"]))
    peak_bin = (float(peak["h_low"]), float(peak["h_high"]))

    # The FE richness breakpoints are fitted at 10 km. The reference at 20%
    # is the log1p-richness optimum, while scaled richness has its optimum at 21%.
    best = [r for r in rows("biodiversity_threshold_scan", predictor="H_nat_10km", method="study_FE")
            if float(r["H"]) == float(r["best_H"])]
    best = unique_index(best, "target")
    fits = [best[(t,)] for t in ("log1p_Species_richness", RICHNESS)]
    slope_ratios = sorted(float(r["beta_low"]) / float(r["beta_high"]) for r in fits)
    sites, studies = int(fits[0]["n_sites"]), int(fits[0]["n_studies"])
    require(all(sum(int(r["n_sites"]) for r in bins) == sites for bins in curves.values()),
            "Percolation bins and threshold fits refer to different sample sizes")

    crop_rows = rows("cropland_intensification_vs_expansion", target=RICHNESS, method="study_FE",
                     land_use="Cropland", interaction="threshold", H_cut="0.40")
    crop = unique_index(crop_rows, "stratum", "habitat", "effect")
    cut = float(crop_rows[0]["H_cut"])
    for stratum in STRATA:
        indices = []
        for habitat in HABITATS:
            es = [crop[stratum, habitat, e] for e in EFFECTS]
            for r in es:
                require(float(r["ci_low"]) <= float(r["estimate"]) <= float(r["ci_high"]),
                        f"Invalid study-clustered interval: {r}")
            indices.append(abs(float(es[1]["estimate"])) - abs(float(es[0]["estimate"])))
        shift = float(crop[stratum, "upper_minus_lower", "reversal_shift"]["estimate"])
        require(np.isclose(indices[1] - indices[0], shift), f"Reversal contrast mismatch: {stratum}")
    return Data(benchmark, curves, float(fits[0]["best_H"]), float(fits[1]["best_H"]), slope_ratios, sites, studies,
                crop, cut, peak_bin)


def signed(number):
    return f"{float(number):+.3f}".replace("-", "−")


def p_label(number):
    p = float(number)
    if p >= 0.001:
        return f"{p:.2g}"
    mantissa, exponent = f"{p:.1e}".split("e")
    return f"{mantissa} × 10$^{{{int(exponent)}}}$"


def label(fig, x, y, s, size=8, **kwargs):
    return fig.text(x / W, 1 - y / H, s, fontsize=size, va="center", **kwargs)


def strip(fig, x, y, width, height):
    fig.add_artist(Rectangle((x / W, 1 - (y + height) / H), width / W, height / H,
                             transform=fig.transFigure, color="#F3F4F6", lw=0, zorder=0))


def axes(fig, x1, top, x2, bottom, **kwargs):
    grid = GridSpec(1, 1, figure=fig, left=x1 / W, right=x2 / W,
                    top=1 - top / H, bottom=1 - bottom / H)
    return fig.add_subplot(grid[0], **kwargs)


def heading(fig, variant, tag, x1, x2, y, title):
    if variant == "C":
        strip(fig, x1 - 2, y - 8, x2 - x1 + 2, 16)
    label(fig, x1 + 1, y - 0.3, tag, 12, weight="bold")
    label(fig, x1 + 16, y, title, 10.2, weight="bold" if variant == "B" else "normal")


def symbol(marker, color, *, hollow=False, line=False):
    return Line2D([], [], marker=marker, ls="-" if line else "none", lw=0.85,
                  color=color, mec=color, mew=0.95, mfc="white" if hollow else color, ms=4.1)


def legend(fig, x, y, handles, labels):
    return fig.legend(handles, labels, loc="center left", bbox_to_anchor=(x / W, 1 - y / H),
                      bbox_transform=fig.transFigure, ncol=len(labels), borderaxespad=0,
                      handlelength=1.55, columnspacing=1.4, handletextpad=0.45, borderpad=0,
                      frameon=False, fontsize=8)


def panel_a(fig, variant, data, p):
    heading(fig, variant, "a", 5, 237, 12, "Cross-study prediction")
    first = data.benchmark[0]
    label(fig, 6, 29, f"NEE 2026 · Scaled abundance · {int(first['n_sites']):,} sites, "
          f"{int(first['n_studies'])} studies", color=SECONDARY)
    legend(fig, 5, 45, [symbol("o", p.pooled, line=True), symbol("D", p.local, hollow=True)],
           ["Pooled ± 1 fold SD", "Within-study local"])
    label(fig, 237, 45, "Pooled R²", ha="right", color=p.pooled)
    ax = axes(fig, 112, 56, 207, 181)
    ax.set(xlim=(-0.45, 0.16), ylim=(-0.6, 7.6), yticks=[], xlabel="Prediction R²")
    ax.set_xticks([-.4, -.2, 0, .15], ["−0.4", "−0.2", "0", "+0.15"])
    ax.spines["left"].set_visible(False)
    ax.axvline(0, **ZERO)
    if variant == "B":
        ax.axvspan(0, max(values(data.benchmark, "within_study_R2")), lw=0, color="#E1EEE7")
    for i, row in enumerate(data.benchmark):
        y = 7 - i
        y_pt = 181 - (y + .6) / 8.2 * 125
        label(fig, 6, y_pt, MODELS[row["model"]], 8.5)
        pooled, local = float(row["pooled_R2"]), float(row["within_study_R2"])
        if variant == "C":
            ax.hlines(y + .18, 0, pooled, color="#BAC5C5", lw=2.4, zorder=1)
        ax.errorbar(pooled, y + .18, xerr=float(row["pooled_R2_fold_sd"]), fmt="o",
                    color=p.pooled, ms=3.7, mew=.5, elinewidth=.85, capsize=0, zorder=3)
        ax.plot(local, y - .18, "D", ms=3.5, mfc="white", mec=p.local, mew=.95, zorder=4)
        if i in (0, 5, 7):
            label(fig, 237, y_pt - .18 / 8.2 * 125, signed(pooled), 8, ha="right", color=p.pooled)
    if variant == "B":
        ax.axhline(2.5, color=GUIDE, lw=.45, zorder=0)
    ceiling = max(values(data.benchmark, "within_study_R2"))
    label(fig, 6, 218, f"1-km within-study ceiling ≤ {signed(ceiling)} (<{int(np.ceil(ceiling * 100))}%).",
          color=SECONDARY)


def panel_b(fig, variant, data, p):
    heading(fig, variant, "b", 245, W - 5, 12, "Landscape percolation")
    label(fig, 246, 29, f"{data.landscape_n:,} sites · {data.landscape_studies} studies · 95% cluster CIs",
          color=SECONDARY)
    left, right = 279, 413
    ax = axes(fig, left, 56, right, 181)
    twin = ax.twinx()
    ax.set(xlim=(0, 100), ylim=(0, 1), xlabel="Natural habitat within 25 km (%)",
           ylabel="Giant-component connectivity")
    twin.set(ylim=(0, .26), ylabel="Edge fragmentation density")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, .25, .5, .75, 1], ["0", "0.25", "0.50", "0.75", "1.0"])
    twin.set_yticks([0, .10, .20, .26], ["0", "0.10", "0.20", "0.26"])
    for side in ("left", "bottom"):
        twin.spines[side].set_visible(False)
    twin.spines["right"].set_visible(True)
    for axis, side, color in [(ax, "left", p.giant), (twin, "right", p.edge)]:
        axis.tick_params(axis="y", colors=color, pad=2)
        axis.spines[side].set_color(color)
        axis.yaxis.label.set_color(color)
        axis.yaxis.labelpad = 2
    if variant == "B":
        half_width = 100 * (data.peak_bin[1] - data.peak_bin[0])
        ax.axvspan(100 * data.cut - half_width, 100 * data.cut + half_width,
                   fc="#308344", alpha=.085, lw=0, zorder=0)
    for fraction in (data.breakpoint, data.cut):
        ax.axvline(100 * fraction, color="#81878A", lw=.65, ls=(0, (2, 2.4)), zorder=0.8)
    for metric, axis, color, ls in ((GIANT, ax, p.giant, "-"), (EDGE, twin, p.edge, (0, (4, 2)))):
        bins = data.curves[metric]
        x = 100 * values(bins, "h_mean")
        axis.fill_between(x, values(bins, "ci_low"), values(bins, "ci_high"),
                          color=color, lw=0, alpha=.20, zorder=1)
        axis.plot(x, values(bins, "mean"), color=color, lw=1.35, ls=ls, zorder=2)
    label(fig, left + (right - left) * data.breakpoint + 1, 45, f"H* = {data.breakpoint:.0%}", ha="right")
    peak_lo, peak_hi = data.peak_bin
    label(fig, left + (right - left) * data.cut - 2, 45,
          f"{100 * peak_lo:.0f}–{peak_hi:.0%} peak edge", color=p.edge)
    low, high = data.slope_ratios
    label(fig, 245, 218, f"10-km richness slopes rise {low:.1f}–{high:.1f}× below "
          f"{100 * data.breakpoint:.0f}–{data.scaled_breakpoint:.0%}.", 7.8, color=SECONDARY)


def shift_text(data, stratum):
    r = data.crop[stratum, "upper_minus_lower", "reversal_shift"]
    return signed(r["estimate"]), "p = " + p_label(r["wald_p"])


def interval(ax, pos, row, color, marker, hollow, horizontal=False):
    mean = float(row["estimate"])
    ends = [[mean - float(row["ci_low"])], [float(row["ci_high"]) - mean]]
    style = dict(fmt=marker, color=color, mfc="white" if hollow else color, mec=color,
                 ms=4.4, mew=.9, elinewidth=.95, capsize=1.8, capthick=.8, zorder=3)
    if horizontal:
        ax.errorbar(mean, pos, xerr=ends, **style)
    else:
        ax.errorbar(pos, mean, yerr=ends, **style)


def panel_c(fig, variant, data, p):
    heading(fig, variant, "c", 5, W - 5, 239, "Cropland expansion and intensification")
    # All versions share the same effect scale and CI endpoints.
    cut = f"{data.cut:.0%}"
    label(fig, 6, 255, f"Scaled species richness · Study fixed effects · Study-clustered 95% CIs · Low natural cover <{cut}, high ≥{cut}",
          color=SECONDARY)
    if variant == "B":
        horizontal_c(fig, data, p)
        return
    legend(fig, 6, 271,
           [symbol("o", p.expansion, line=True), symbol("s", p.intensive, hollow=True, line=True)],
           ["Expansion (minimal cropland − minimal primary)", "Intensification (intensive − minimal cropland)"])
    ticks = [-.6, -.4, -.2, 0, .2]
    centers = []
    if variant == "A":
        ax = axes(fig, 39, 284, W - 8, 362)
        ax.set(xlim=(-.7, 7.2), ylim=(-.64, .36), ylabel="Richness change", yticks=ticks)
        ax.set_xticks([0, 1, 2.75, 3.75, 5.5, 6.5], ["Low", "High"] * 3)
        ax.axhline(0, **ZERO)
    else:
        width = (W - 39 - 8 - 2 * 7) / 3
        shared = None
    for i, (stratum, name) in enumerate(STRATA.items()):
        if variant == "C":
            left = 39 + i * (width + 7)
            strip(fig, left, 282, width, 13)
            label(fig, left + width / 2, 288.5, name, 8.5, ha="center", weight="bold")
            ax = axes(fig, left, 298, left + width, 371, sharey=shared)
            ax.set(xlim=(-.65, 1.65), ylim=(-.64, .36), yticks=ticks)
            ax.set_xticks([0, 1], ["Low", "High"])
            ax.axhline(0, **ZERO)
            if shared is None:
                shared = ax
                ax.set_ylabel("Richness change")
            else:
                ax.spines["left"].set_visible(False)
                ax.tick_params(axis="y", left=False, labelleft=False)
            center = left + width / 2
            offset = 0
        else:
            offset = i * 2.75
            center = 39 + (offset + .5 + .7) / 7.9 * (W - 8 - 39)
            label(fig, center, 387, name, 8.5, ha="center", weight="bold")
        centers.append((center, stratum))
        for j, habitat in enumerate(HABITATS):
            for k, effect in enumerate(EFFECTS):
                pos = offset + j + (-.145 if k == 0 else .145)
                interval(ax, pos, data.crop[stratum, habitat, effect],
                         (p.expansion, p.intensive)[k], ("o", "s")[k], k == 1)
    for center, stratum in centers:
        shift, test = shift_text(data, stratum)
        label(fig, center, 402, f"{shift}   {test}", ha="center")
    label(fig, 6, 420, "Reversal shift (high − low) compares |intensification| − |expansion| across habitat classes.",
          color=SECONDARY)


def horizontal_c(fig, data, p):
    legend(fig, 6, 271, [symbol("o", p.expansion), symbol("D", p.intensive, hollow=True)],
           ["Low natural habitat", "High natural habitat"])
    label(fig, 363, 271, "Reversal shift", 8.5, weight="bold")
    ax = axes(fig, 128, 281, 348, 381)
    ax.set(xlim=(-.64, .36), ylim=(-.7, 6.1), yticks=[], xlabel="Change in scaled species richness")
    ax.set_xticks([-.6, -.4, -.2, 0, .2])
    ax.spines["left"].set_visible(False)
    ax.axvline(0, **ZERO)
    for sep in (1.6, 3.85):
        ax.axhline(sep, color=GUIDE, lw=.45, zorder=0)
    for i, (stratum, name) in enumerate(STRATA.items()):
        upper = 5.4 - i * 2.25
        center = 381 - (upper - .45 + .7) / 6.8 * 100
        label(fig, 6, center, name, 8.5, weight="bold")
        shift, test = shift_text(data, stratum)
        label(fig, 363, center - 5, shift, 8.5, weight="bold" if stratum == "Tropical" else "normal")
        label(fig, 363, center + 5.5, test)
        for k, effect in enumerate(EFFECTS):
            y = upper - k * .9
            label(fig, 62, 381 - (y + .7) / 6.8 * 100, effect.capitalize(), 8.5)
            for j, habitat in enumerate(HABITATS):
                interval(ax, y + (.205 if j == 0 else -.205), data.crop[stratum, habitat, effect],
                         (p.expansion, p.intensive)[j], ("o", "D")[j], j == 1, horizontal=True)
    label(fig, 6, 411, "Expansion = minimal cropland − minimal primary. Intensification = intensive − minimal cropland.",
          color=SECONDARY)
    label(fig, 6, 422, "Reversal shift (high − low) = Δ(|intensification| − |expansion|); pointwise Wald p (tropical intense n = 29, 10 <40%).",
          color=SECONDARY)


def draw(variant, data):
    fig = Figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), dpi=300)
    canvas = FigureCanvasAgg(fig)
    palette = PALETTES[variant]
    panel_a(fig, variant, data, palette)
    panel_b(fig, variant, data, palette)
    panel_c(fig, variant, data, palette)
    canvas.draw()
    bounds = fig.bbox
    renderer = canvas.get_renderer()
    for item in fig.findobj(Text):
        if item.get_visible() and item.get_text():
            box = item.get_window_extent(renderer)
            require(bounds.contains(*box.min) and bounds.contains(*box.max),
                    f"Variant {variant}: text outside physical page: {item.get_text()}")
    stem = OUT / f"Fig1_variant_{variant}"
    metadata = {"Title": f"Local biodiversity and metacommunity distillation (variant {variant})",
                "CreationDate": None, "ModDate": None}
    fig.savefig(stem.with_suffix(".pdf"), format="pdf", metadata=metadata, bbox_inches=None)
    fig.savefig(stem.with_suffix(".png"), format="png", dpi=300, bbox_inches=None)
    fig.clear()
    return stem.with_suffix(".pdf")


def poppler(command, *args):
    return subprocess.check_output([command, *map(str, args)], encoding="utf-8", errors="replace")


def audit_pdf(path):
    pdf = path.read_bytes()
    image_count = len(re.findall(rb"/Subtype\s*/Image\b", pdf))
    media_boxes = re.findall(rb"/MediaBox\s*\[\s*([-.\d\s]+?)\s*\]", pdf)
    require(len(media_boxes) == 1, f"Expected one physical page in {path.name}")
    x1, y1, x2, y2 = map(float, media_boxes[0].split())
    width, height = x2 - x1, y2 - y1
    mm_w, mm_h = width * 25.4 / 72, height * 25.4 / 72
    images = re.findall(r"^\s*\d+\s+\d+\s+", poppler("pdfimages", "-list", path), re.M)
    fonts = [s for s in poppler("pdffonts", path).splitlines()[2:] if s.strip()]
    require(image_count == len(images) == 0, f"Embedded bitmap in {path.name}")
    require(abs(mm_w - WIDTH_MM) <= .2 and abs(width - W) <= .5 and 145 <= mm_h <= 152,
            f"Physical page dimensions failed for {path.name}")
    require(fonts and all("TrueType" in s and re.search(r"\byes\s+yes\b", s) for s in fonts),
            f"Expected embedded subset TrueType fonts in {path.name}")
    return dict(page_width_pt=round(width, 8), page_height_pt=round(height, 8),
                page_width_mm=round(mm_w, 8), page_height_mm=round(mm_h, 8),
                subtype_image_count=image_count, poppler_image_count=len(images),
                embedded_subset_truetype_fonts=True, passed=True)


def main():
    data = load_data()
    style = {
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 9.5, "axes.titlesize": 10,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": .65, "ytick.major.width": .65,
        "xtick.major.pad": 2.5, "ytick.major.pad": 2.5, "axes.labelpad": 2.5,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": SECONDARY,
        "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .65,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "legend.frameon": False, "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": None, "figure.autolayout": False, "figure.constrained_layout.use": False,
    }
    audited = {}
    with mpl.rc_context(rc=style):
        for variant in PALETTES:
            path = draw(variant, data)
            audited[path.name] = audit_pdf(path)
    winner_pdf = ROOT / "Fig1_LocalBiodiversity_Metacommunity_Distillation_Pilot.pdf"
    winner_png = ROOT / "Fig1_LocalBiodiversity_Metacommunity_Distillation_Pilot.png"
    winner_pdf.write_bytes((OUT / "Fig1_variant_B.pdf").read_bytes())
    winner_png.write_bytes((OUT / "Fig1_variant_B.png").read_bytes())
    audited[winner_pdf.name] = audit_pdf(winner_pdf)
    (OUT / "vector_audit.json").write_text(json.dumps(audited, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audited, indent=2))
    print("\nPanel c | scaled species richness | study_FE | Cropland | H_cut = 0.40")
    fields = ["stratum", "habitat", "effect", "estimate", "ci_low", "ci_high", "wald_p"]
    writer = csv.DictWriter(sys.stdout, fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for stratum in STRATA:
        for habitat in HABITATS:
            for effect in EFFECTS:
                writer.writerow(data.crop[stratum, habitat, effect])
        writer.writerow(data.crop[stratum, "upper_minus_lower", "reversal_shift"])


if __name__ == "__main__":
    main()
