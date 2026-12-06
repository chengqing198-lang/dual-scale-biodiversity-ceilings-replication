"""Phase 2 Figure 2. Run with Python, matplotlib, pandas, Pillow and PyMuPDF.

The layout coordinates are typographic points measured from the upper left.
All scientific marks and result annotations originate in the eight tables.
The operational R² threshold is a design criterion supplied in the figure brief.
Visual references: figure_candidates/STYLE_PROVENANCE.md in the parent project.
"""

from pathlib import Path
import json
import math
import re
import shutil
from contextlib import contextmanager
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image
import pymupdf


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
OUT = ROOT / "figure_candidates"
WIDTH_MM = 159.2
PT = 72 / 25.4
DPI = 300
# Selection documented in figure_candidates/VISUAL_JURY_LOG.md.
SELECTED = "Fig2_variant_B"
GO = 0.08
CROSS, BLOCK = "CrossStudy_NEE2026", "SpatialBlock_Full31k"
STRICT = "BioTIME2_Strict_gt10km"
WITHIN, POOLED = "within_study_R2", "pooled_R2"
TARGETS = ("Scaled_Geometric_mean_abundance", "Scaled_Species_richness",
           "log1p_Species_richness")
AB, RICH, LOG = TARGETS
TARGET_NAMES = ("Scaled abundance", "Scaled richness", "log(richness+1)")
SHORT = ("Abund.", "Rich.", "Log")
PARTS = ("Grid_1km_EarthEnv", "Grid_100m_Pixel", "Grid_10m_Pixel",
         "Exact_Reported_Coords")
SCALES = ("1 km", "100 m", "10 m", "Exact")
SBM, B2, B5, PROBE, CANOPY, M5 = MODELS = (
    "Nystrom_SBM", "B2_StaticLocal_GBDT", "B5_TheoryFactorized_CHANS_Distillation",
    "P2_M2_10m_AlphaEarth_LinearProbe", "P2_M1_10m_PhysStruct_CHANS",
    "P2_M5_10m_Hybrid_Distillation")
MODEL_NAMES = ("Nyström SBM", "B2 static GBDT", "B5 1-km CHANS",
               "10-m AlphaEarth probe¹", "10-m canopy + WC CHANS", "10-m hybrid distillation (M5)")
EARTH, HYBRID = "ZS_1km_EarthEnv_Ridge", "ZS_10m_Hybrid_RS_Distillation"
GPS, COARSE = "HighPrec_GPS", "Coarse_Rounded"
TAXA = ("Birds", "Plants", "Mammals", "Invertebrates", "Reptiles")
SLATE, TEAL, OCHRE = "#2B3A42", "#1B7F79", "#D9822B"
BRICK, STEEL, GREY = "#B84A39", "#4A749C", "#8A949A"
PALE, RULE, WHITE = "#F6F7F8", "#CFD5D6", "#FFFFFF"
COLORS, MARKERS = (STEEL, OCHRE, TEAL), ("o", "s", "D")
RC = {"font.family": "DejaVu Sans", "font.size": 6.7, "pdf.fonttype": 42,
      "ps.fonttype": 42, "pdf.use14corefonts": False, "axes.linewidth": .65,
      "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": .7,
      "figure.facecolor": WHITE, "savefig.facecolor": WHITE, "savefig.bbox": None}


def signed(value, digits=3):
    return f"{value:+.{digits}f}".replace("-", "−")


def number(value, digits=3):
    return f"{value:.{digits}f}".replace("-", "−")


def pvalue(value):
    if value >= .001:
        return f"{value:.4f}"
    mantissa, power = f"{value:.1e}".split("e")
    superscript = str(int(power)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{mantissa}×10{superscript}"


def unique(frame, key):
    values = frame[key].unique()
    if len(values) != 1:
        raise ValueError(f"Expected one {key}, found {values}")
    return values[0]


class Results:
    def __init__(self):
        self.sources = {}

        def read(name, index, **filters):
            table = pd.read_csv(TABLES / f"{name}.csv")
            self.sources[f"{name}.csv"] = len(table)
            for key, value in filters.items():
                table = table.loc[table[key] == value]
            keyed = table.set_index(index)
            if not keyed.index.is_unique:
                raise ValueError(f"Duplicate keys in {name}: {index}")
            return keyed

        self.ceil = read("dual_scale_spatial_ceiling", ["target", "partition"], regime=CROSS)
        self.bench = read("phase2_benchmark_summary", ["regime", "model", "target"])
        self.pairs = read("phase2_paired_significance", ["regime", "target", "metric"],
                          model=M5, comparator=B5)
        self.prec = read("phase2_coord_precision_stratified", ["stratum", "model", "target"],
                         regime=CROSS)
        self.hinge = read("phase2_percolation_10m_vs_1km", "target", habitat_metric="wc_nat_500m")
        self.hstar = unique(self.hinge.loc[list(TARGETS)], "best_H_star")
        self.zs = read("biotime2_zeroshot_validation", "model", scope=STRICT, target=LOG)
        self.zpair = read("biotime2_zeroshot_paired_tests", "model", scope=STRICT, target=LOG,
                          metric=WITHIN, comparator=EARTH).loc[HYBRID]
        self.taxa = read("biotime2_zeroshot_by_taxon", ["taxon", "model"], target=LOG)
        self.gaps = [(r, m, t) for r in (CROSS, BLOCK) for m in MODELS for t in TARGETS
                     if (r, m, t) not in self.bench.index]
        if any(m != SBM for r, m, t in self.gaps):
            raise ValueError(f"Unexpected missing benchmark combinations: {self.gaps}")
        for regime, target, metric in self.contrasts:
            row = self.pairs.loc[regime, target, metric]
            diff = self.score(regime, M5, target, metric) - self.score(regime, B5, target, metric)
            if not np.isclose(diff, row.model_minus_comparator):
                raise ValueError("Mismatch between benchmark and paired estimate")
        if not np.isclose(self.zs.loc[HYBRID, WITHIN] - self.zs.loc[EARTH, WITHIN],
                          self.zpair.model_minus_1km):
            raise ValueError("Mismatch between strict transfer and paired estimate")

    contrasts = ((CROSS, LOG, WITHIN), (BLOCK, AB, POOLED), (BLOCK, RICH, POOLED))

    def ceiling(self, target):
        return [self.ceil.at[(target, part), "within_study_R2_ceiling"] for part in PARTS]

    def score(self, regime, model, target, metric=WITHIN):
        return self.bench.at[(regime, model, target), metric]

    def gain(self, stratum, model, target):
        return self.prec.at[(stratum, model, target), WITHIN] - self.prec.at[(stratum, B5, target), WITHIN]

    def cohort(self, frame):
        return f"{unique(frame, 'n_sites'):,} sites · {unique(frame, 'n_studies'):,} studies"

    def tax(self, taxon, model):
        return self.taxa.at[(taxon, model), WITHIN]


def scale(limits, ends):
    lo, hi = limits
    start, stop = ends
    return lambda value: start + (value - lo) * (stop - start) / (hi - lo)


class Page:
    """A vector plotting surface. Marks stay in points on the fixed-size PDF."""
    def __init__(self, height_mm):
        self.w, self.h = WIDTH_MM * PT, height_mm * PT
        self.fig = plt.figure(figsize=(WIDTH_MM / 25.4, height_mm / 25.4), dpi=144)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, self.w), ylim=(self.h, 0))
        self.ax.set_axis_off()

    def txt(self, x, y, text, size=6.7, color=SLATE, bold=False, ha="left"):
        return self.ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=color,
                            fontweight="bold" if bold else "normal", clip_on=False, zorder=5)

    def line(self, xs, ys, c=SLATE, lw=.65, dash=False):
        self.ax.plot(xs, ys, color=c, lw=lw, linestyle=(0, (2.1, 2.1)) if dash else "-",
                     solid_capstyle="butt", zorder=2)

    def dot(self, x, y, c=TEAL, marker="o", size=3.3, hollow=False):
        self.ax.plot(x, y, linestyle="none", marker=marker, markersize=size,
                     markerfacecolor=WHITE if hollow else c, markeredgecolor=c,
                     markeredgewidth=.7, zorder=4)

    def band(self, l, t, w, h, color=PALE):
        self.ax.add_patch(Rectangle((l, t), w, h, facecolor=color, edgecolor="none", zorder=0))

    def header(self, x, y, tag, title):
        self.txt(x, y, tag, 8.5, bold=True)
        self.txt(x + 12, y, title, 8.3, bold=True)

    def xaxis(self, x, y, limits, ticks, digits=2, labels=None):
        self.line([x(limits[0]), x(limits[1])], [y, y])
        for i, v in enumerate(ticks):
            self.line([x(v)] * 2, [y, y+2])
            lab = labels[i] if labels else ("0" if v == 0 else number(v, digits))
            self.txt(x(v), y+7.4, lab, 6.5, ha="center")

    def yaxis(self, left, y, limits, ticks, digits=2):
        self.line([left]*2, [y(v) for v in limits])
        for v in ticks:
            self.line([left-2, left], [y(v)]*2)
            self.txt(left-4, y(v), "0" if v == 0 else number(v, digits), 6.5, ha="right")

    def refx(self, x, top, bottom):
        self.line([x]*2, [top, bottom], GREY, .6, True)

    def refy(self, y, left, right):
        self.line([left, right], [y]*2, GREY, .6, True)

    def interval(self, x, y, lo, value, hi, color, marker="o"):
        self.line([x(lo), x(hi)], [y]*2, color, 1.0)
        for end in [lo, hi]:
            self.line([x(end)]*2, [y-1.7, y+1.7], color)
        self.dot(x(value), y, color, marker, 3.4)

    def text_check(self):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        labels = [(t.get_text(), t.get_window_extent(renderer)) for t in self.ax.texts]
        collisions = []
        for idx, (name, box) in enumerate(labels):
            if not (self.fig.bbox.contains(*box.p0) and self.fig.bbox.contains(*box.p1)):
                collisions.append(f"page edge: {name}")
            for other, prior in labels[:idx]:
                if box.overlaps(prior):
                    collisions.append(f"{other} / {name}")
        if collisions:
            raise ValueError("Text collision(s): " + " | ".join(collisions))
        return len(labels)


def response_key(p, y):
    for i, x in enumerate((11, 94, 171)):
        p.dot(x, y, COLORS[i], MARKERS[i], 3.4)
        p.txt(x+6, y, TARGET_NAMES[i], 6.5)
    p.txt(440, y, "¹ Remote sensing only. WC = WorldCover.", 6.5, ha="right")


def ceiling_lines(p, d, xs, y):
    for i, t in enumerate(TARGETS):
        ys = [y(v) for v in d.ceiling(t)]
        xx_target = np.asarray(xs)+(i-1)*1.2
        p.line(xx_target, ys, COLORS[i], .85)
        for xx, yy in zip(xx_target, ys):
            p.dot(xx, yy, COLORS[i], MARKERS[i], 3.2)


def paired_rows(p, d, left, right, y):
    """Three prespecified M5–B5 study-bootstrap contrasts; the p column is Wilcoxon."""
    p.txt(left, y, "M5 − B5", 7.0, bold=True)
    p.txt(left+65, y, "B5 → M5", 6.5)
    p.txt(right-64, y, "Δ, 95% CI", 6.5, ha="center")
    p.txt(right, y, "Paired P", 6.5, ha="right")
    x = scale((0, .08), (right-85, right-44))
    p.refx(x(0), y+7, y+37)
    for j, ((regime, t, metric), label) in enumerate(zip(d.contrasts,
                                            ("Study · log", "Block · abund.", "Block · rich."))):
        row = d.pairs.loc[regime, t, metric]
        i = TARGETS.index(t)
        yy = y+11+j*11.5
        p.txt(left, yy, label, 6.5)
        digits = 4 if regime==CROSS else 3
        p.txt(left+52, yy, " → ".join(signed(d.score(regime,m,t,metric),digits) for m in (B5,M5)), 6.5)
        p.interval(x, yy, row.ci_low, row.model_minus_comparator, row.ci_high, COLORS[i], MARKERS[i])
        p.txt(right, yy, pvalue(row.wilcoxon_p), 6.5, ha="right")
    p.xaxis(x,y+40,(0,.08),(0,.08))
    p.txt(left, y+57, "Study = cross-study within R² · Block = spatial-block pooled R²", 6.5)


def precision_sample(p, d, left, y):
    for j, (s, name) in enumerate(((GPS, "Precise GPS"), (COARSE, "Rounded"))):
        p.txt(left, y+j*9, f"{name}  {d.cohort(d.prec.loc[s])}", 6.5)


def hinge_title(d):
    return f"10-m natural cover within 500 m · H* = {d.hstar:.0%}"


def gps_note(d):
    r2 = d.prec.at[(GPS,M5,RICH),WITHIN]
    return f"GPS M5 · richness R² {r2:.4f} · log gain {signed(d.gain(GPS,M5,LOG),4)}"


def realized_range(d):
    values = [d.score(CROSS,SBM,AB)] + [d.score(CROSS,M5,t) for t in TARGETS]
    return f"Realized R² for SBM and M5 spans {min(values):.3f}–{max(values):.3f}."


def transfer_summary(p, d, left, y):
    z = d.zpair
    p.txt(left, y, f"Δwithin R²  {signed(z.model_minus_1km,4)}", 7.1, TEAL, bold=True)
    p.txt(left, y+10, f"95% CI [{signed(z.ci_low,4)}, {signed(z.ci_high,4)}] · P = {pvalue(z.wilcoxon_p)}", 6.6)


def model_key(p, left, y, compact=False):
    p.dot(left+2, y, SLATE, hollow=True)
    p.txt(left+8, y, "1-km EarthEnv", 6.5)
    second = left + (66 if compact else 78)
    p.dot(second, y, TEAL, "D")
    p.txt(second+6, y, "10-m hybrid RS distillation", 6.5)


def taxon_plot(p, d, names, left, right, top, gap, joined):
    x = scale((-.105, .043), (left+59, right))
    p.refx(x(0), top-4, top+4*gap+5)
    for j, name in enumerate(names):
        yy = top+j*gap
        p.txt(left, yy, name)
        v0, v1 = (d.tax(name, m) for m in (EARTH, HYBRID))
        if joined:
            p.line([x(v0), x(v1)], [yy]*2, GREY, 1)
        dy = 0 if joined else 1.7
        p.dot(x(v0), yy-dy, SLATE, hollow=True)
        p.dot(x(v1), yy+dy, TEAL, "D")
    p.xaxis(x, top+4*gap+8, (-.105,.043), (-.10,-.05,0,.04))


def classic(d):
    p = Page(167)
    p.header(7, 10, "a", "Spatial ceiling and realized prediction")
    p.txt(19, 23, d.cohort(d.ceil) + " · cross-study")
    p.txt(19, 39, "Theoretical ceiling · within-study R²", 7.1, bold=True)
    l, r = 39, 207
    y = scale((.60,.92), (109,51))
    p.yaxis(l, y, (.60,.92), (.60,.75,.90))
    xs = np.linspace(l+9,r-6,4)
    ceiling_lines(p, d, xs, y)
    for xx, label in zip(xs, SCALES):
        p.txt(xx, 117, label, ha="center")
    p.txt(19, 135, "Realized R² in held-out studies", 7.1, bold=True)
    y = scale((0,.09), (197,150))
    p.yaxis(l, y, (0,.09), (0,.04,GO))
    for yy in (112, 146):
        p.line([l-2,l+2], [yy+1.3,yy-1.3])
    p.refy(y(GO), l, r)
    p.txt(r, y(GO)-5.2, "Go/no-go", 6.5, ha="right")
    for j, model in enumerate((SBM,M5)):
        mid = (78,162)[j]
        for i,t in enumerate(TARGETS):
            if (CROSS, model, t) in d.bench.index:
                p.dot(mid + (i-1)*6 if model==M5 else mid, y(d.score(CROSS,model,t)),
                      COLORS[i], MARKERS[i], 4)
        p.txt(mid, 205, ("Nyström SBM","10-m hybrid M5")[j], ha="center")
    p.txt(19, 217, realized_range(d), 6.5)
    p.txt(19, 227, "SBM available for scaled abundance only.", 6.5)

    left, right = 229, 443
    p.header(left, 10, "b", "Model ablation and paired gains")
    p.txt(left+12, 24, "Held-out studies · within-study R²")
    lim = (-.023,.035)
    x = scale(lim, (327,439))
    p.refx(x(0), 37, 118)
    for j,(m,name) in enumerate(zip(MODELS, MODEL_NAMES)):
        yy = 42+14*j
        p.txt(left+2, yy, name, 6.6, bold=m==M5)
        for i,t in enumerate(TARGETS):
            if (CROSS,m,t) in d.bench.index:
                p.dot(x(d.score(CROSS,m,t)), yy+(i-1)*3.15, COLORS[i], MARKERS[i], 3.0)
    p.xaxis(x, 122, lim, (-.02,0,.02))
    p.txt(left+2, 144, "Log richness · B2 → B5 → M5", 6.7)
    p.txt(left+2, 155, " → ".join(signed(d.score(CROSS,m,LOG),4) for m in (B2,B5,M5)), 7.1, TEAL)
    paired_rows(p, d, left+2, right-1, 173)

    p.header(7, 243, "c", "Coordinate precision and habitat cover")
    precision_sample(p,d,19,257)
    p.txt(19,274,gps_note(d),6.5)
    p.txt(19, 283, "Δwithin R² relative to 1-km B5", 7.1, bold=True)
    yl = (-.043,.045)
    y = scale(yl, (355,306))
    p.yaxis(33,y,yl,(-.04,0,.04))
    for leftx, m, name in ((43,M5,"Hybrid M5"), (139,PROBE,"AlphaEarth probe")):
        xs = [leftx,leftx+45]
        p.txt(np.mean(xs), 297, name, 6.6, bold=True, ha="center")
        p.refy(y(0), xs[0]-3, xs[1]+3)
        for i,t in enumerate(TARGETS):
            ys = [y(d.gain(s,m,t)) for s in (GPS,COARSE)]
            p.line(xs,ys,COLORS[i],.8)
            for xx, yy in zip(xs,ys):
                p.dot(xx,yy,COLORS[i],MARKERS[i],3.2)
        for xx, name in zip(xs,("GPS","Rounded")):
            p.txt(xx,365,name,6.5,ha="center")
    p.txt(19, 385, hinge_title(d), 7.1, bold=True)
    p.txt(19, 397, "Slope below / slope above the cover threshold")
    for i,t in enumerate(TARGETS):
        leftx = 19 + i*66
        val = d.hinge.at[t,"slope_ratio_below_vs_above"]
        p.txt(leftx, 411, SHORT[i],6.5)
        p.line([leftx,leftx+val*7], [423]*2, COLORS[i], 2.1)
        p.txt(leftx,436,f"{val:.2f}×",6.7)

    p.header(229,243,"d","Zero-shot transfer to BioTIME 2.0")
    p.txt(241,257,f"{d.cohort(d.zs)} · >10 km from PREDICTS",6.6)
    p.txt(231,275,"log(richness+1) · overall within-study R²",7.0,bold=True)
    x = scale((-.014,.018), (347,434))
    for j,(m,label,c,mk) in enumerate(((EARTH,"1-km EarthEnv",SLATE,"o"),(HYBRID,"10-m hybrid RS",TEAL,"D"))):
        yy = 289+j*12
        v = d.zs.at[m,WITHIN]
        p.txt(231,yy,label,6.6)
        p.txt(303,yy,signed(v),6.5,c)
        p.line([x(0),x(v)],[yy]*2,c,1.0)
        p.dot(x(v),yy,c,mk,hollow=m==EARTH)
    p.refx(x(0),282,307)
    transfer_summary(p,d,231,318)
    p.txt(231,348,"Taxon-specific within-study R²",7.0,bold=True)
    model_key(p,231,361)
    taxon_plot(p,d,TAXA,231,437,377,12,False)
    response_key(p,460)
    return p


def editorial(d):
    p = Page(163)
    p.header(7,10,"a","Spatial resolution and prediction")
    p.txt(19,23,d.cohort(d.ceil))
    p.txt(19,36,"Cross-study ceiling · within-study R²",6.8,bold=True)
    y = scale((0,.92),(168,49))
    p.yaxis(30,y,(0,.92),(0,.30,.60,.90))
    xs = np.linspace(42,166,4)
    ceiling_lines(p,d,xs,y)
    for xx,s in zip(xs,SCALES):
        p.txt(xx,178,s,6.5,ha="center")
    # A detached inset sits in the unoccupied lower-right portion of the ceiling plot.
    p.txt(58,103,"Realized within-study R²",6.6,bold=True)
    lim = (0,.09)
    x = scale(lim,(91,169))
    p.refx(x(GO),118,151)
    p.txt(x(GO),113,"Go/no-go",6.5,ha="center")
    for j,m in enumerate((SBM,M5)):
        yy = 127+14*j
        p.txt(59,yy,("SBM","M5")[j],6.5)
        for i,t in enumerate(TARGETS):
            if (CROSS,m,t) in d.bench.index:
                p.dot(x(d.score(CROSS,m,t)),yy+(i-1)*3.15,COLORS[i],MARKERS[i],3.0)
    p.xaxis(x,150,lim,(0,.04,GO))
    p.txt(19,191,"Exact = reported coordinates.",6.5)
    p.txt(19,201,realized_range(d),6.5)
    p.txt(19,211,"SBM available for scaled abundance only.",6.5)

    left,right = 188,443
    p.header(left,10,"b","Pooled and within-study prediction")
    p.txt(left+12,23,"R²")
    for xx, name, filled in ((219,"Pooled",False),(258,"Within study",True)):
        p.dot(xx,23,SLATE,hollow=not filled)
        p.txt(xx+6,23,name,6.5)
    for xx, name, block in ((315,"Cross-study",False),(381,"Spatial block",True)):
        p.line([xx,xx+10],[23]*2,GREY if block else SLATE,.9,block)
        p.txt(xx+13,23,name,6.5)
    xstarts = (285,341,397)
    bounds = ((-.04,.065),(-.025,.046),(-.09,.30))
    for i,t in enumerate(TARGETS):
        p.txt(xstarts[i]+21,41,SHORT[i],6.6,COLORS[i],bold=True,ha="center")
        x = scale(bounds[i],(xstarts[i],xstarts[i]+42))
        p.refx(x(0),49,124)
        for j,m in enumerate(MODELS):
            yy = 54+13*j
            if i==0:
                p.txt(left+1,yy,MODEL_NAMES[j],6.5,bold=m==M5)
            if (CROSS,m,t) not in d.bench.index:
                p.txt(xstarts[i]+21,yy,"—",6.5,GREY,ha="center")
                continue
            for regime, offset, color in ((CROSS,-2.3,COLORS[i]),(BLOCK,2.3,GREY)):
                if (regime,m,t) not in d.bench.index:
                    continue
                v0,v1 = (d.score(regime,m,t,metric) for metric in (POOLED,WITHIN))
                y_row = yy+offset
                p.line([x(v0),x(v1)],[y_row]*2,color,.8,regime==BLOCK)
                p.dot(x(v0),y_row,color,size=3.2,hollow=True)
                p.dot(x(v1),y_row,color,size=2.6)
        ticks = ((0,.05),(0,.04),(0,.3))[i]
        p.xaxis(x,128,bounds[i],ticks)
    p.txt(left+1,151,"Cross-study log richness, within R² · B2 → B5 → M5",6.6)
    p.txt(left+1,162," → ".join(signed(d.score(CROSS,m,LOG),4) for m in (B2,B5,M5)),7.1,TEAL)
    paired_rows(p,d,left+1,right-1,180)

    p.header(7,248,"c","GPS precision and the habitat threshold")
    precision_sample(p,d,19,261)
    p.txt(19,278,gps_note(d),6.5)
    p.txt(9,287,"Δwithin R² over B5",7,bold=True)
    for xx,lab,filled in ((104,"Rounded",False),(159,"Precise GPS",True)):
        p.dot(xx,287,SLATE,hollow=not filled)
        p.txt(xx+6,287,lab,6.5)
    lim = (-.042,.046)
    x = scale(lim,(94,210))
    p.refx(x(0),298,360)
    for j,m in enumerate((M5,PROBE)):
        ys = [302+j*34+i*9 for i in range(3)]
        p.txt(9,ys[1],"Hybrid M5" if m==M5 else "AlphaEarth",6.6,bold=True)
        for i,t in enumerate(TARGETS):
            yy = ys[i]
            p.txt(62,yy,SHORT[i],6.5,COLORS[i])
            v0,v1 = (d.gain(s,m,t) for s in (COARSE,GPS))
            p.line([x(v0),x(v1)],[yy]*2,COLORS[i],.9)
            p.dot(x(v0),yy,COLORS[i],hollow=True)
            p.dot(x(v1),yy,COLORS[i])
    p.xaxis(x,362,lim,(-.04,0,.04))
    p.txt(9,384,hinge_title(d),7.0,bold=True)
    p.txt(9,396,"Fitted slope",6.5)
    for xx,lab,filled in ((77,"Above H*",False),(129,"Below H*",True)):
        p.dot(xx,396,SLATE,hollow=not filled)
        p.txt(xx+6,396,lab,6.5)
    p.txt(209,396,"Ratio",6.5,ha="right")
    x = scale((0,.82),(59,178))
    for i,t in enumerate(TARGETS):
        row = d.hinge.loc[t]
        yy = 407+10*i
        p.txt(9,yy,SHORT[i],6.5)
        p.line([x(row.slope_above),x(row.slope_below)],[yy]*2,COLORS[i],.85)
        p.dot(x(row.slope_above),yy,COLORS[i],hollow=True)
        p.dot(x(row.slope_below),yy,COLORS[i])
        p.txt(209,yy,f"{row.slope_ratio_below_vs_above:.2f}×",6.5,ha="right")
    p.xaxis(x,433,(0,.82),(0,.4,.8),digits=1)

    left = 227
    p.header(left,248,"d","Zero-shot transfer by taxon")
    p.txt(left+12,261,"PREDICTS → BioTIME 2.0 · >10 km")
    p.txt(left+12,273,d.cohort(d.zs))
    p.txt(left+1,290,"log(richness+1) · within-study R²",7.0,bold=True)
    model_key(p,left+1,302)
    # Overall and taxon-level estimates use the same scale.
    x = scale((-.105,.043),(left+60,437))
    p.refx(x(0),312,326)
    p.txt(left+1,319,"All sites",6.7,bold=True)
    v0,v1 = d.zs.at[EARTH,WITHIN], d.zs.at[HYBRID,WITHIN]
    p.line([x(v0),x(v1)],[319]*2,GREY,1.0)
    p.dot(x(v0),319,SLATE,hollow=True)
    p.dot(x(v1),319,TEAL,"D")
    order = sorted(TAXA,key=lambda t:d.tax(t,HYBRID),reverse=True)
    taxon_plot(p,d,order,left+1,437,338,13,True)
    transfer_summary(p,d,left+1,421)
    response_key(p,455)
    return p


def small_multiples(d):
    p = Page(167)
    p.header(7,10,"a","How much within-study variation is spatially resolvable?")
    p.txt(441,10,d.cohort(d.ceil),6.5,ha="right")
    p.txt(19,24,"Theoretical ceiling by grid resolution",7,bold=True)
    p.txt(324,24,"Realized R² · cross-study",7,bold=True)
    for i,t in enumerate(TARGETS):
        left = 15+i*103
        xs = np.linspace(left+5,left+86,4)
        y = scale((.60,.92),(89,52))
        if i%2==0:
            p.band(left-6,32,98,72)
        p.txt(left,40,TARGET_NAMES[i],6.6,bold=True)
        vals = d.ceiling(t)
        p.line(xs,[y(v) for v in vals],COLORS[i],.95)
        for xx,v,lab in zip(xs,vals,SCALES):
            p.dot(xx,y(v),COLORS[i],MARKERS[i],3)
            p.txt(xx,y(v)-7.6,number(v),6.5,ha="center")
            p.txt(xx,97,lab,6.5,ha="center")
    lim = (0,.09)
    x = scale(lim,(373,440))
    p.refx(x(GO),43,91)
    p.txt(x(GO),37,"Go/no-go",6.5,ha="center")
    for j,(m,t) in enumerate([(SBM,AB)]+[(M5,t) for t in TARGETS]):
        yy = 49+j*12
        i = TARGETS.index(t)
        v = d.score(CROSS,m,t)
        p.txt(319,yy,("SBM" if m==SBM else "M5")+" · "+SHORT[i],6.5)
        p.dot(x(v),yy,COLORS[i],MARKERS[i],3)
        p.txt(x(v)+4,yy,number(v),6.5)
    p.xaxis(x,92,lim,(0,.04,GO))
    p.txt(19,115,"Exact = reported coordinates. Nyström SBM was evaluated for scaled abundance only.",6.5)

    p.header(7,136,"b","Model ablation across three biodiversity responses")
    p.txt(441,136,"Cross-study within R²",6.5,ha="right")
    starts = (126,235,344)
    lim = (-.024,.046)
    for j,(m,name) in enumerate(zip(MODELS,MODEL_NAMES)):
        yy = 166+j*12
        if j%2==1:
            p.band(9,yy-5.5,432,11)
        p.txt(19,yy,name,6.7,bold=m==M5)
    for i,t in enumerate(TARGETS):
        left = starts[i]
        x = scale(lim,(left,left+80))
        p.txt(left,151,TARGET_NAMES[i],6.65,COLORS[i],bold=True)
        p.refx(x(0),159,232)
        for j,m in enumerate(MODELS):
            yy = 166+j*12
            if (CROSS,m,t) not in d.bench.index:
                p.txt(x(0)+5,yy,"—",6.5,GREY)
                continue
            v = d.score(CROSS,m,t)
            p.line([x(0),x(v)],[yy]*2,COLORS[i],.9)
            p.dot(x(v),yy,COLORS[i],MARKERS[i],3.15)
            if v < 0:
                p.txt(x(v)-4.5,yy,signed(v,4),6.5,ha="right")
            else:
                p.txt(x(v)+4.5,yy,signed(v,4),6.5)
    p.txt(19,245,"M5 − B5",7,bold=True)
    p.txt(19,256,"Paired gains",6.5)
    p.txt(19,273,"Δ, 95% CI",6.5)
    for i,(regime,t,metric) in enumerate(d.contrasts):
        left = (111,220,331)[i]
        row = d.pairs.loc[regime,t,metric]
        name = ("Study · log","Block · abundance","Block · richness")[i]
        p.txt(left,243,name,6.5,bold=True)
        digits = 4 if regime==CROSS else 3
        p.txt(left,254," → ".join(signed(d.score(regime,m,t,metric),digits) for m in (B5,M5)),6.5)
        p.txt(left,264,f"P = {pvalue(row.wilcoxon_p)}",6.5)
        x = scale((0,.08),(left,left+58))
        p.refx(x(0),270,276)
        p.interval(x,273,row.ci_low,row.model_minus_comparator,row.ci_high,COLORS[TARGETS.index(t)])
        p.txt(x(row.ci_high)+3.5,273,signed(row.model_minus_comparator),6.5)
    p.txt(19,285,"Study = cross-study within R² · Block = spatial-block pooled R² · ¹ Remote sensing only · WC = WorldCover",6.5)

    p.header(7,301,"c","Precision of reported coordinates")
    precision_sample(p,d,19,314)
    p.txt(19,331,gps_note(d),6.5)
    p.txt(19,339,"Δwithin R² over B5 · GPS / rounded",7.0,bold=True)
    for j,m in enumerate((M5,PROBE)):
        l = (67,143)[j]
        p.txt(l,352,"Hybrid M5" if j==0 else "AlphaEarth",6.5,bold=True)
        for i,t in enumerate(TARGETS):
            yy = 360+i*15
            if j==0:
                p.txt(11,yy,SHORT[i],6.5,COLORS[i])
            gps,rounded = (d.gain(s,m,t) for s in (GPS,COARSE))
            x = scale((-.043,.045),(l,l+58))
            p.line([x(gps),x(rounded)],[yy]*2,COLORS[i],.75)
            p.dot(x(gps),yy,COLORS[i],size=2.9)
            p.dot(x(rounded),yy,COLORS[i],size=3.2,hollow=True)
            p.txt(l,yy+6.8,f"{signed(gps,4)} / {signed(rounded,4)}",6.5)
    p.txt(11,410,hinge_title(d),7.0,bold=True)
    p.txt(11,422,"Slope below / above H*",6.5)
    for i,t in enumerate(TARGETS):
        p.txt(11+i*68,435,f"{SHORT[i]}  {d.hinge.at[t,'slope_ratio_below_vs_above']:.2f}×",6.5,COLORS[i])

    left = 227
    p.header(left,301,"d","PREDICTS → BioTIME 2.0")
    p.txt(left+12,314,f"{d.cohort(d.zs)} · >10 km",6.5)
    p.txt(left+2,329,"Zero-shot log(richness+1) · within-study R²",6.7,bold=True)
    p.txt(left+48,344,"EarthEnv",6.5)
    p.txt(left+95,344,"Hybrid RS",6.5)
    p.txt(left+165,344,"Gain",6.5)
    rows = ("Overall",*TAXA)
    diffs = [(d.zs.at[EARTH,WITHIN],d.zs.at[HYBRID,WITHIN])] + [
        (d.tax(t,EARTH),d.tax(t,HYBRID)) for t in TAXA]
    maxgain = max(v1-v0 for v0,v1 in diffs)
    x = scale((0,maxgain),(left+148,left+181))
    p.refx(x(0),351,426)
    for i,(name,(v0,v1)) in enumerate(zip(rows,diffs)):
        yy = 358+i*12
        if i%2==0:
            p.band(left,yy-5.5,214,11)
        p.txt(left+2,yy,name,6.5,bold=i==0)
        p.txt(left+83,yy,signed(v0),6.5,ha="right")
        p.txt(left+128,yy,signed(v1),6.5,ha="right")
        diff = v1-v0
        if i==0:
            p.interval(x,yy,d.zpair.ci_low,diff,d.zpair.ci_high,TEAL)
        else:
            p.line([x(0),x(diff)],[yy]*2,TEAL,.8)
            p.dot(x(diff),yy,TEAL,size=2.8)
        end = d.zpair.ci_high if i==0 else diff
        p.txt(x(end)+4.3,yy,signed(diff),6.5)
    p.txt(left+2,435,"EarthEnv at 1 km · hybrid RS distillation at 10 m",6.5)
    p.line([9,441],[448]*2,RULE,.65)
    v = d.zpair
    p.txt(11,460,"Overall zero-shot gain",7,bold=True)
    p.txt(111,460,f"Δwithin R²  {signed(v.model_minus_1km,4)}",7,TEAL,bold=True)
    p.txt(223,460,f"95% CI [{signed(v.ci_low,4)}, {signed(v.ci_high,4)}]       P = {pvalue(v.wilcoxon_p)}",6.7)
    return p


def audit(stem, label_count):
    """Read the exported page, PDF font programs and PNG physical-resolution tag."""
    with pymupdf.open(stem.with_suffix(".pdf")) as doc:
        if len(doc) != 1:
            raise ValueError("Expected one figure per PDF")
        page = doc[0]
        box_type, mediabox = doc.xref_get_key(page.xref,"MediaBox")
        if box_type != "array":
            raise ValueError("Missing page dimensions")
        x0,y0,x1,y1 = map(float,mediabox.strip("[]").split())
        w,h = (x1-x0)/PT,(y1-y0)/PT
        bitmap_objects = sum(doc.xref_get_key(i,"Subtype") == ("name","/Image")
                             for i in range(1,doc.xref_length()))
        bitmaps = max(bitmap_objects,len(page.get_image_info()),len(page.get_images(full=True)))
        fonts = []
        for xref, _, kind, name, *_ in page.get_fonts(full=True):
            _, ext, _, program = doc.extract_font(xref)
            descendants = doc.xref_get_key(xref,"DescendantFonts")[1]
            descendant = int(re.search(r"(\d+)\s+0\s+R",descendants).group(1))
            subtype = doc.xref_get_key(descendant,"Subtype")[1]
            descriptor = int(doc.xref_get_key(descendant,"FontDescriptor")[1].split()[0])
            font_file = doc.xref_get_key(descriptor,"FontFile2")
            subset = bool(re.match(r"^[A-Z]{6}\+",name))
            valid = (subset and kind=="Type0" and subtype=="/CIDFontType2" and
                     font_file[0]=="xref" and ext=="ttf" and program[:4]==b"\x00\x01\x00\x00")
            if not valid:
                raise ValueError(f"Expected an embedded subset TrueType font: {name}")
            fonts.append(dict(name=name,subtype=subtype,embedded=True,subset=True,
                              font_stream="FontFile2",bytes=len(program)))
        spans = [s for b in page.get_text("dict")["blocks"] if "lines" in b
                 for line in b["lines"] for s in line["spans"]]
        sizes = [s["size"] for s in spans]
        if (not math.isclose(w,WIDTH_MM,abs_tol=.0001) or not 140<=h<=168 or bitmaps or
                not fonts or not sizes or min(sizes)<6.499 or max(sizes)>8.501):
            raise ValueError(f"PDF print specification failed for {stem.name}")
        vector_paths = len(page.get_drawings())
        if not vector_paths:
            raise ValueError("Expected vector drawing paths")
    with Image.open(stem.with_suffix(".png")) as img:
        pixels = img.size
        dpi = img.info["dpi"]
        if (not all(abs(v-DPI)<.02 for v in dpi) or
                any(abs(actual-mm/25.4*DPI)>1 for actual,mm in zip(pixels,(w,h)))):
            raise ValueError("PNG size or resolution mismatch")
        img.verify()
    return dict(width_mm=round(w,4),height_mm=round(h,4),media_box_pt=[x0,y0,x1,y1],
                n_bitmaps=bitmaps,bitmap_image_objects=bitmap_objects,vector_paths=vector_paths,
                truetype_subset_fonts=True,fonts=fonts,font_size_range_pt=[min(sizes),max(sizes)],
                pdf_fonttype=matplotlib.rcParams["pdf.fonttype"],ps_fonttype=matplotlib.rcParams["ps.fonttype"],
                png_pixels=pixels,png_dpi=round(sum(dpi)/2),png_dpi_from_pHYs=dpi,
                text_labels_checked=label_count,text_bbox_overlaps=0)


@contextmanager
def export_directory():
    # Renamed files retain the staging ACL on Windows. Inherit the shared
    # output directory's ACL so the published figures can be opened by readers.
    staging = OUT / f".fig2-{uuid4().hex}"
    staging.mkdir()
    try:
        yield staging
    finally:
        for file in staging.iterdir():
            file.unlink()
        staging.rmdir()


def main():
    data = Results()
    OUT.mkdir(parents=True,exist_ok=True)
    result = {"sources": data.sources, "missing_benchmark_rows": data.gaps,
              "operational_threshold": {"value": GO, "source": "figure brief"},
              "selected_variant": SELECTED, "main_figure": ["Fig2.pdf","Fig2.png"],
              "variants": {}}
    with matplotlib.rc_context(RC), export_directory() as staging:
        for letter,draw in zip("ABC",(classic,editorial,small_multiples)):
            page = draw(data)
            try:
                labels = page.text_check()
                stem = staging / f"Fig2_variant_{letter}"
                page.fig.savefig(stem.with_suffix(".pdf"),metadata={"Title":"Spatial resolution and biodiversity prediction"})
                page.fig.savefig(stem.with_suffix(".png"),dpi=DPI)
                result["variants"][stem.name] = audit(stem,labels)
            finally:
                plt.close(page.fig)
        for suffix in (".pdf",".png"):
            shutil.copyfile(staging/(SELECTED+suffix), staging/("Fig2"+suffix))
        (staging/"vector_audit_fig2.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
        for path in staging.iterdir():
            path.replace(OUT/path.name)
    for name, record in result["variants"].items():
        print(name,record["width_mm"],record["height_mm"],"mm;",record["n_bitmaps"],"bitmaps")


if __name__ == "__main__":
    main()
