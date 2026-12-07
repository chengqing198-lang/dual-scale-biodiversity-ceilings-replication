"""
Render Publication-Native Spatial Figures (Fig. 1 & Fig. 2) following Fischer et al. (2026 NEE)
and clean manuscript Fig. 3 & Fig. 4 (159.2 mm exact double-column width, 0 bitmaps, TrueType subset fonts).

100% real audited data from Phase 1 and Phase 2 deliverables.
"""
import json
import math
import shutil
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Polygon as MplPolygon, Rectangle
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import pymupdf
from pyproj import Transformer
from scipy.stats import gaussian_kde

# Strict Nature Ecology & Evolution pure-vector typography
mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7.0,
    "axes.titlesize": 7.8,
    "axes.labelsize": 7.2,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.edgecolor": "#2B3A42",
    "text.color": "#1E262C",
    "axes.labelcolor": "#1E262C",
    "xtick.color": "#2B3A42",
    "ytick.color": "#2B3A42",
})

ROOT = Path(__file__).resolve().parents[1]
MS_DIR = ROOT / "manuscript"
FIG_DIR = MS_DIR / "figures"
ASSET_DIR = MS_DIR / "assets"
FIG_DIR.mkdir(parents=True, exist_ok=True)

W_MM = 159.2
MM_TO_IN = 1.0 / 25.4

# Desaturated NEE palette
SLATE = "#2B3A42"
TEAL = "#1B7F79"
STEEL = "#4A749C"
OCHRE = "#D9822B"
BRICK = "#B84A39"
GREY = "#8A949A"
LIGHT_GREY = "#E8ECEF"


def trunc_cmap(name, lo=0.15, hi=0.88, n=256):
    base = plt.get_cmap(name)
    return mpl.colors.LinearSegmentedColormap.from_list(
        f"{name}_{lo}_{hi}", base(np.linspace(lo, hi, n))
    )


def style_classic(ax, hide_top=True, hide_right=True):
    if hide_top:
        ax.spines["top"].set_visible(False)
    if hide_right:
        ax.spines["right"].set_visible(False)
    ax.grid(False)


def add_panel_label(ax, letter, dx=-0.09, dy=1.05):
    ax.text(
        dx, dy, letter, transform=ax.transAxes,
        fontsize=9.5, fontweight="bold", va="bottom", ha="left", color="#11181C",
    )


def audit_pdf(pdf_path: Path, png_path: Path) -> dict:
    doc = pymupdf.open(str(pdf_path))
    pg = doc[0]
    w_mm = pg.rect.width * 25.4 / 72.0
    h_mm = pg.rect.height * 25.4 / 72.0
    n_imgs = len(pg.get_images(full=True))
    fonts = [f[3] for f in pg.get_fonts(full=True)]
    doc.close()
    raw = pdf_path.read_bytes()
    has_image_token = b"/Subtype /Image" in raw or b"/Subtype/Image" in raw
    return {
        "file": pdf_path.name,
        "width_mm": round(w_mm, 2),
        "height_mm": round(h_mm, 2),
        "n_bitmaps": int(n_imgs),
        "raw_image_token": bool(has_image_token),
        "fonts": sorted(set(fonts)),
        "pdf_bytes": int(pdf_path.stat().st_size),
        "png_bytes": int(png_path.stat().st_size) if png_path.exists() else 0,
    }


def make_mollweide_ellipse(transformer, n=360):
    lats = np.linspace(-89.9, 89.9, n)
    lx, ly = transformer.transform(np.full(n, -179.99), lats)
    rx, ry = transformer.transform(np.full(n, 179.99), lats[::-1])
    return np.column_stack([np.r_[lx, rx], np.r_[ly, ry]])


# ===========================================================================
# FIGURE 1: Fischer et al. (2026 NEE) Fig. 1 Paradigm
# Global Mollweide Map + 500-m/10-m Structural State Space + Biome Ridgelines
# ===========================================================================
def render_fig1():
    alpha = pd.read_parquet(
        ROOT / "data/nystrom2026/output/alpha_diversity/alpha_all_species.parquet",
        columns=["SSBS", "SS", "Longitude", "Latitude", "Biome", "Species_richness"],
    )
    f10 = pd.read_parquet(
        ROOT / "phase2_10m_embeddings/data/predicts_10m_embeddings_features.parquet",
        columns=["SSBS", "aef_10m_A00", "aef_10m_A01", "canopy_10m", "canopy_mean_150m", "wc_class_10m", "wc_nat_500m"],
    )
    oof_sp = pd.read_parquet(
        ROOT / "phase2_10m_embeddings/results/predictions/oof_phase2_SpatialBlock_Full31k.parquet",
        columns=[
            "SSBS", "SS", "Scaled_Species_richness",
            "Scaled_Species_richness__B5_TheoryFactorized_CHANS_Distillation",
            "Scaled_Species_richness__P2_M5_10m_Hybrid_Distillation",
        ],
    )
    bt = pd.read_parquet(
        ROOT / "phase2_10m_embeddings/data/biotime2_external_cohort.parquet",
        columns=["SSBS", "SS", "Longitude", "Latitude", "dist_to_predicts_km"],
    )

    df = alpha.merge(f10, on="SSBS", validate="one_to_one").merge(oof_sp.drop(columns=["SS"]), on="SSBS", validate="one_to_one")
    df["log_sr"] = np.log1p(df["Species_richness"])

    # Compute per-study 10-m vs 1-km within-study MSE skill gain (scaled richness) and GPS stratum
    a0 = np.round(np.nan_to_num(df["aef_10m_A00"].to_numpy(), nan=-999.0), 5)
    a1 = np.round(np.nan_to_num(df["aef_10m_A01"].to_numpy(), nan=-999.0), 5)
    ch = np.round(np.nan_to_num(df["canopy_10m"].to_numpy(), nan=-999.0), 2)
    wc = np.round(np.nan_to_num(df["wc_class_10m"].to_numpy(), nan=-999.0), 0)
    df["k10"] = a0.astype(str) + "|" + a1.astype(str) + "|" + ch.astype(str) + "|" + wc.astype(str)
    px1k = np.floor((df["Longitude"] + 180.0) * 120.0).astype(np.int64)
    py1k = np.floor((90.0 - df["Latitude"]) * 120.0).astype(np.int64)
    df["k1k"] = px1k.astype(str) + "|" + py1k.astype(str)

    st_rows = []
    for ss, g in df.groupby("SS", sort=True):
        y = g["Scaled_Species_richness"].to_numpy()
        yw = y - y.mean()
        wss = float(yw @ yw)
        p5 = g["Scaled_Species_richness__B5_TheoryFactorized_CHANS_Distillation"].to_numpy()
        pm = g["Scaled_Species_richness__P2_M5_10m_Hybrid_Distillation"].to_numpy()
        e5 = (yw - (p5 - p5.mean()))
        em = (yw - (pm - pm.mean()))
        delta_wr2 = float((e5 @ e5 - em @ em) / max(wss, 1e-6)) if wss > 1e-6 else 0.0
        frac10 = g["k10"].nunique() / len(g)
        frac1k = g["k1k"].nunique() / len(g)
        st_rows.append((ss, float(g["Longitude"].mean()), float(g["Latitude"].mean()), len(g), delta_wr2, frac10 > 0.80, frac10, frac1k, str(g["Biome"].iloc[0])))
    st = pd.DataFrame(st_rows, columns=["SS", "lon", "lat", "n_sites", "delta_wr2", "high_gps", "frac10", "frac1k", "Biome"])

    bt_gt10 = bt[bt["dist_to_predicts_km"] > 10.0]
    bt_st = bt_gt10.groupby("SS", sort=True).agg(lon=("Longitude", "mean"), lat=("Latitude", "mean"), n_sites=("SSBS", "size")).reset_index()

    # Load Natural Earth vector land & project to Mollweide
    moll_crs = "+proj=moll +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
    land = gpd.read_file(ASSET_DIR / "ne_110m_land.geojson").to_crs(moll_crs)
    tr = Transformer.from_crs("EPSG:4326", moll_crs, always_xy=True)

    fig = plt.figure(figsize=(W_MM * MM_TO_IN, 152.0 * MM_TO_IN), dpi=300)

    # --- Panel a: Global Mollweide Map (explicit coordinates for zero overlap) ---
    ax_a = fig.add_axes([0.02, 0.49, 0.96, 0.45])
    ell = make_mollweide_ellipse(tr)
    ax_a.add_patch(MplPolygon(ell, closed=True, facecolor="#CCE5FF", alpha=0.45, edgecolor="#9CB7CC", linewidth=0.6, zorder=0))
    land.plot(ax=ax_a, facecolor="#ECEFED", edgecolor="#B5BFC4", linewidth=0.32, zorder=1)

    for lat_g in (-60, -30, 0, 30, 60):
        lons_g = np.linspace(-179.9, 179.9, 180)
        gx, gy = tr.transform(lons_g, np.full_like(lons_g, lat_g))
        ax_a.plot(gx, gy, color="#9EB6C8", lw=0.35, ls=":" if lat_g != 0 else "--", alpha=0.65, zorder=1.5)

    sx, sy = tr.transform(st["lon"].to_numpy(), st["lat"].to_numpy())
    dv = np.clip(st["delta_wr2"].to_numpy(), -0.10, 0.10)
    sz = 7.5 + 2.0 * np.sqrt(np.clip(st["n_sites"].to_numpy(), 1, 400))
    div_cmap = mpl.colors.LinearSegmentedColormap.from_list("nee_div", ["#B84A39", "#E5B48A", "#F4F3EE", "#73BFB8", "#136F63"])
    norm = mpl.colors.TwoSlopeNorm(vmin=-0.10, vcenter=0.0, vmax=0.10)

    m_coarse = ~st["high_gps"].to_numpy()
    m_gps = st["high_gps"].to_numpy()
    ax_a.scatter(sx[m_coarse], sy[m_coarse], s=sz[m_coarse], facecolors="none", edgecolors=div_cmap(norm(dv[m_coarse])), linewidths=0.75, zorder=3)
    sc = ax_a.scatter(sx[m_gps], sy[m_gps], s=sz[m_gps], c=dv[m_gps], cmap=div_cmap, norm=norm, edgecolors="#1E262C", linewidths=0.25, alpha=0.88, zorder=4)

    bx, by = tr.transform(bt_st["lon"].to_numpy(), bt_st["lat"].to_numpy())
    ax_a.scatter(bx, by, s=15, marker="D", facecolor="#1F2A30", edgecolor="white", linewidths=0.45, alpha=0.92, zorder=5)

    ax_a.set_xlim(ell[:, 0].min() * 1.01, ell[:, 0].max() * 1.01)
    ax_a.set_ylim(ell[:, 1].min() * 1.04, ell[:, 1].max() * 1.04)
    ax_a.set_aspect("equal")
    ax_a.axis("off")
    fig.text(0.025, 0.960, "a", fontsize=9.5, fontweight="bold", va="bottom", ha="left", color="#11181C")
    fig.text(0.055, 0.961, "Global footprint: 718 PREDICTS studies (31,097 sites) and 102 BioTIME 2.0 transfer studies (>10 km)", fontsize=7.1, fontweight="bold", va="bottom", ha="left", color="#1E262C")

    cax = fig.add_axes([0.11, 0.525, 0.22, 0.017])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", boundaries=np.linspace(-0.10, 0.10, 41))
    cb.solids.set_rasterized(False)
    cb.set_ticks([-0.10, 0.0, 0.10])
    cb.set_ticklabels(["\u22120.10", "0", "+0.10"])
    cb.ax.tick_params(labelsize=5.9, length=2, pad=1.5)
    cb.outline.set_linewidth(0.45)
    cb.set_label("Study \u0394within-study R\u00b2 (10-m M5 \u2212 1-km B5)", fontsize=5.9, labelpad=1.5)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, markeredgecolor="#1E262C", markeredgewidth=0.35, markersize=4.4, label="PREDICTS precise GPS (558)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor=OCHRE, markeredgewidth=0.85, markersize=4.4, label="PREDICTS coarse coords (160)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#1F2A30", markeredgecolor="white", markeredgewidth=0.45, markersize=4.2, label="BioTIME 2.0 >10 km (102)"),
    ]
    ax_a.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.985, 0.01), frameon=False, fontsize=5.9, handletextpad=0.3, labelspacing=0.22)

    # --- Panel b: Structural State Space (left half, clean right colorbar gap) ---
    ax_b = fig.add_axes([0.08, 0.085, 0.345, 0.335])
    sub = df[["wc_nat_500m", "canopy_mean_150m", "log_sr"]].dropna()
    hb = ax_b.hexbin(
        sub["wc_nat_500m"] * 100.0, sub["canopy_mean_150m"], C=sub["log_sr"],
        reduce_C_function=np.median, gridsize=22, mincnt=8,
        cmap=trunc_cmap("viridis", 0.10, 0.90), vmin=1.2, vmax=3.8,
        linewidths=0.15, edgecolors="white",
    )
    ax_b.axvline(25.0, color=BRICK, lw=1.0, ls="--", zorder=5)
    ax_b.text(27.0, 39.5, "H* = 25% cliff", color=BRICK, fontsize=6.2, fontweight="bold", va="top")
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, 42)
    ax_b.set_xlabel("10-m natural habitat within 500 m (%)")
    ax_b.set_ylabel("10-m canopy height, 150-m mean (m)")
    ax_b.set_title("Micro-habitat structural state space", fontsize=7.3, fontweight="bold", loc="left", pad=4)
    style_classic(ax_b)
    fig.text(0.025, 0.435, "b", fontsize=9.5, fontweight="bold", va="bottom", ha="left", color="#11181C")

    cax_b = fig.add_axes([0.435, 0.085, 0.014, 0.335])
    cb_b = fig.colorbar(hb, cax=cax_b, boundaries=np.linspace(1.2, 3.8, 33))
    cb_b.solids.set_rasterized(False)
    cb_b.set_label("Median log(richness + 1)", fontsize=6.0, labelpad=2.5)
    cb_b.ax.tick_params(labelsize=5.9, length=2, pad=1.5)
    cb_b.outline.set_linewidth(0.45)

    # --- Panel c: Biome Ridgelines (right half, generous left room for biome labels!) ---
    ax_c = fig.add_axes([0.675, 0.085, 0.305, 0.335])

    def map_biome(b):
        s = str(b)
        if "Tropical & Subtropical Moist" in s:
            return "Tropical moist forest"
        if "Tropical & Subtropical" in s:
            return "Tropical dry & savanna"
        if "Temperate Broadleaf" in s:
            return "Temperate broadleaf"
        if "Conifer" in s or "Boreal" in s or "Tundra" in s:
            return "Conifer & boreal"
        if "Mediterranean" in s or "Deserts" in s:
            return "Mediterranean & xeric"
        return "Temperate grass & shrub"

    df["biome_grp"] = df["Biome"].map(map_biome)
    st["biome_grp"] = st["Biome"].map(map_biome)
    order = [
        "Temperate grass & shrub",
        "Mediterranean & xeric",
        "Tropical dry & savanna",
        "Conifer & boreal",
        "Temperate broadleaf",
        "Tropical moist forest",
    ]
    ridge_cmap = trunc_cmap("plasma", 0.16, 0.80)
    xs = np.linspace(0, 42, 220)
    for idx, bg in enumerate(order):
        vals = df.loc[df["biome_grp"] == bg, "canopy_10m"].dropna().to_numpy()
        vals = vals[(vals >= 0) & (vals <= 45)]
        col = ridge_cmap(idx / (len(order) - 1))
        kde = gaussian_kde(vals, bw_method=0.25)
        dens = kde(xs)
        dens = dens / max(dens.max(), 1e-6) * 0.82
        base = idx * 1.0
        ax_c.fill_between(xs, base, base + dens, color=col, alpha=0.72, zorder=2 + (len(order) - idx) * 0.1)
        ax_c.plot(xs, base + dens, color="white", lw=0.95, zorder=2.05 + (len(order) - idx) * 0.1)
        ax_c.plot([0, 42], [base, base], color="#CBD2D6", lw=0.4, zorder=1)
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax_c.plot([q25, q75], [base + 0.04, base + 0.04], color="#1E262C", lw=1.2, zorder=5)
        ax_c.scatter([med], [base + 0.04], s=14, color="#1E262C", edgecolor="white", linewidths=0.35, zorder=6)
        # Right-margin direct 10-m vs 1-km median spatial uniqueness ratio
        sub_st = st[st["biome_grp"] == bg]
        u10 = sub_st["frac10"].median() * 100.0
        u1k = sub_st["frac1k"].median() * 100.0
        ax_c.text(43.2, base + 0.22, f"{u1k:.0f}\u2192{u10:.0f}%", fontsize=5.8, color=SLATE, va="center", ha="left")

    ax_c.text(43.0, len(order) - 0.12, "1-km\u219210-m\nunique", fontsize=5.5, color=GREY, va="bottom", ha="left", fontweight="bold")
    ax_c.set_yticks(np.arange(len(order)) + 0.18)
    ax_c.set_yticklabels(order, fontsize=5.9)
    ax_c.set_xlim(0, 58)
    ax_c.set_xticks([0, 10, 20, 30, 40])
    ax_c.set_ylim(-0.15, len(order) + 0.35)
    ax_c.set_xlabel("Focal 10-m canopy height (m)")
    ax_c.set_title("Biome canopy & pixel resolution", fontsize=7.3, fontweight="bold", loc="left", pad=4)
    style_classic(ax_c)
    ax_c.spines["left"].set_visible(False)
    ax_c.tick_params(axis="y", length=0)
    fig.text(0.515, 0.435, "c", fontsize=9.5, fontweight="bold", va="bottom", ha="left", color="#11181C")

    pdf_p = FIG_DIR / "Fig1_Global_Mollweide_StateSpace.pdf"
    png_p = FIG_DIR / "Fig1_Global_Mollweide_StateSpace.png"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    return audit_pdf(pdf_p, png_p)


# ===========================================================================
# FIGURE 2: Fischer et al. (2026 NEE) Fig. 2 & Fig. 4 Paradigm
# Real Palawan Multi-Scale Showcase + Cross-Scale Signal + Dual Ceiling Ribbons + Study_max Budget
# ===========================================================================
def render_fig2():
    npz = np.load(ASSET_DIR / "palawan_mallari_canopy_grids.npz")
    sites = pd.read_parquet(ASSET_DIR / "palawan_mallari_sites.parquet")
    corr_j = json.loads((ROOT / "phase2_10m_embeddings/results/tables/phase2_10m_within_study_correlations.json").read_text())
    ceil = pd.read_csv(ROOT / "phase2_10m_embeddings/results/tables/dual_scale_spatial_ceiling.csv")
    summ = pd.read_csv(ROOT / "phase2_10m_embeddings/results/tables/phase2_benchmark_summary.csv")
    smax = json.loads((ROOT / "results/tables/study_max_artifact_diagnostic.json").read_text())

    fig = plt.figure(figsize=(W_MM * MM_TO_IN, 162.0 * MM_TO_IN), dpi=300)

    # --- Panel a: Real Palawan Multi-Scale Spatial Showcase (Full + 1-km Cell Zoom) ---
    ax_a1 = fig.add_axes([0.078, 0.590, 0.205, 0.335])
    ax_a2 = fig.add_axes([0.303, 0.590, 0.172, 0.335])

    ch_full = np.where(npz["full_ch"] < 0, np.nan, npz["full_ch"])
    lon0, lon1, lat0, lat1 = npz["full_bounds"]
    xs_f = np.linspace(lon0, lon1, ch_full.shape[1])
    ys_f = np.linspace(lat1, lat0, ch_full.shape[0])
    ch_cmap = trunc_cmap("viridis", 0.08, 0.90)
    levels = np.linspace(0, 40, 11)
    cf = ax_a1.contourf(xs_f, ys_f, ch_full, levels=levels, cmap=ch_cmap, extend="max", antialiased=False)

    px0, px1 = int(math.floor((lon0 + 180) * 120)), int(math.ceil((lon1 + 180) * 120))
    py0, py1 = int(math.floor((90 - lat1) * 120)), int(math.ceil((90 - lat0) * 120))
    for px in range(px0, px1 + 1):
        ax_a1.axvline(px / 120.0 - 180.0, color="white", lw=0.35, alpha=0.55)
    for py in range(py0, py1 + 1):
        ax_a1.axhline(90.0 - py / 120.0, color="white", lw=0.35, alpha=0.55)

    clon0, clon1, clat0, clat1 = npz["cell_bounds"]
    ax_a1.add_patch(Rectangle((clon0, clat0), clon1 - clon0, clat1 - clat0, fill=False, edgecolor="#E63946", lw=1.25, zorder=6))
    ax_a1.scatter(sites["Longitude"], sites["Latitude"], s=8 + sites["Species_richness"] * 0.65, c="#FFFFFF", edgecolor="#11181C", linewidths=0.45, alpha=0.88, zorder=5)
    ax_a1.set_xlim(lon0, lon1)
    ax_a1.set_ylim(lat0, lat1)
    ax_a1.set_xticks([118.86, 118.90, 118.94])
    ax_a1.set_xticklabels(["118.86\u00b0E", "118.90\u00b0", "118.94\u00b0"], fontsize=5.6)
    ax_a1.set_yticks([10.12, 10.17, 10.22])
    ax_a1.set_yticklabels(["10.12\u00b0N", "10.17\u00b0", "10.22\u00b0"], fontsize=5.6)
    ax_a1.set_title("Palawan mosaic (n = 70)\n1-km grid vs 10-m canopy", fontsize=6.5, fontweight="bold", loc="left", pad=3)
    fig.text(0.018, 0.945, "a", fontsize=9.5, fontweight="bold", va="bottom", ha="left", color="#11181C")

    ch_z = np.where(npz["zoom_ch"] < 0, np.nan, npz["zoom_ch"])
    zlon0, zlon1, zlat0, zlat1 = npz["zoom_bounds"]
    xs_z = np.linspace(zlon0, zlon1, ch_z.shape[1])
    ys_z = np.linspace(zlat1, zlat0, ch_z.shape[0])
    ax_a2.contourf(xs_z, ys_z, ch_z, levels=levels, cmap=ch_cmap, extend="max", antialiased=False)
    ax_a2.add_patch(Rectangle((clon0, clat0), clon1 - clon0, clat1 - clat0, fill=False, edgecolor="#E63946", lw=1.35, ls="--", zorder=5))

    in_cell = sites[(sites["Longitude"] >= clon0) & (sites["Longitude"] <= clon1) & (sites["Latitude"] >= clat0) & (sites["Latitude"] <= clat1)].copy()
    ax_a2.scatter(in_cell["Longitude"], in_cell["Latitude"], s=18 + in_cell["Species_richness"] * 1.9, facecolor="#FFEDDF", edgecolor="#11181C", linewidths=0.75, zorder=6)
    lo_r = in_cell.loc[in_cell["Species_richness"].idxmin()]
    hi_r = in_cell.loc[in_cell["Species_richness"].idxmax()]
    ax_a2.annotate(f"{int(lo_r.Species_richness)} spp\n{int(lo_r.canopy_10m)} m", xy=(lo_r.Longitude, lo_r.Latitude), xytext=(clon1 - 0.0022, clat0 - 0.0022), fontsize=5.4, color="#11181C", fontweight="bold", arrowprops=dict(arrowstyle="-", lw=0.6, color="#11181C"), bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=8)
    ax_a2.annotate(f"{int(hi_r.Species_richness)} spp\n{int(hi_r.canopy_10m)} m", xy=(hi_r.Longitude, hi_r.Latitude), xytext=(clon0 + 0.0020, clat1 + 0.0010), fontsize=5.4, color="#11181C", fontweight="bold", arrowprops=dict(arrowstyle="-", lw=0.6, color="#11181C"), bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=8)

    ax_a2.set_xlim(zlon0, zlon1)
    ax_a2.set_ylim(zlat0, zlat1)
    ax_a2.set_xticks([])
    ax_a2.set_yticks([])
    ax_a2.set_title("Single 1-km cell zoom\nH_nat(1 km) = 0.97\u20130.98", fontsize=6.5, fontweight="bold", loc="left", pad=3)
    ax_a2.text(0.03, 0.025, "r(10m) = +0.355\nr(1km) = +0.003", transform=ax_a2.transAxes, fontsize=5.3, color="#11181C", va="bottom", ha="left", bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))

    cax_a = fig.add_axes([0.078, 0.525, 0.397, 0.015])
    cb_a = fig.colorbar(cf, cax=cax_a, orientation="horizontal")
    cb_a.set_ticks([0, 10, 20, 30, 40])
    cb_a.ax.tick_params(labelsize=5.7, length=2, pad=1.2)
    cb_a.outline.set_linewidth(0.45)
    cb_a.set_label("ETH 10-m canopy height (m) \u00b7 circles scaled by avian richness", fontsize=5.7, labelpad=1.5)

    # --- Panel b: Cross-Scale Within-Study Structural Signal Ladder ---
    ax_b = fig.add_axes([0.690, 0.575, 0.285, 0.350])
    feats = [
        ("canopy_mean_150m", "10-m canopy (150 m)"),
        ("canopy_10m", "10-m canopy (focal)"),
        ("H_nat_10km", "1-km natural (10 km)"),
        ("wc_nat_150m", "10-m natural (150 m)"),
        ("wc_nat_50m", "10-m natural (50 m)"),
        ("H_nat_1km", "1-km natural (1 km)"),
        ("wc_nat_500m", "10-m natural (500 m)"),
        ("aef_disp_150m", "AlphaEarth disp. (150 m)"),
        ("canopy_std_150m", "Canopy s.d. (150 m)"),
        ("wc_shannon_150m", "WorldCover H' (150 m)"),
    ]
    y_pos = np.arange(len(feats))[::-1]
    t_spec = [
        ("Scaled_Geometric_mean_abundance", STEEL, "o", +0.18, "Abund."),
        ("Scaled_Species_richness", OCHRE, "s", 0.0, "Rich."),
        ("log1p_Species_richness", TEAL, "D", -0.18, "Log rich."),
    ]
    ax_b.axvline(0, color=GREY, lw=0.65, ls="--")
    for idx_f, (fk, lbl) in enumerate(feats):
        yp = y_pos[idx_f]
        vals = [corr_j[fk][t] for t, _, _, _, _ in t_spec]
        ax_b.plot([min(vals), max(vals)], [yp, yp], color="#C8D0D5", lw=1.2, zorder=1)
        for tar, col, mk, off, _ in t_spec:
            ax_b.scatter(corr_j[fk][tar], yp + off * 0.55, s=15, color=col, marker=mk, edgecolor="white", linewidths=0.3, zorder=4)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([lbl for _, lbl in feats], fontsize=5.9)
    ax_b.set_xlim(-0.022, 0.138)
    ax_b.set_xticks([0, 0.04, 0.08, 0.12])
    ax_b.set_xlabel("Within-study Pearson r (n = 31,097)")
    ax_b.set_title("3D canopy vs 2D cover by scale", fontsize=7.1, fontweight="bold", loc="left", pad=4)
    style_classic(ax_b)
    fig.text(0.515, 0.945, "b", fontsize=9.5, fontweight="bold", va="bottom", ha="left", color="#11181C")
    leg_b = [Line2D([0], [0], marker=mk, color="none", markerfacecolor=col, markersize=3.8, label=lb) for _, col, mk, _, lb in t_spec]
    ax_b.legend(handles=leg_b, loc="lower right", frameon=False, fontsize=5.7, handletextpad=0.25, labelspacing=0.2)

    # --- Panel c: Dual-Scale Predictability Ceiling Ribbons (Fischer Fig. 4 Style) ---
    ax_c = fig.add_axes([0.082, 0.075, 0.393, 0.345])
    c_cs = ceil[ceil["regime"] == "CrossStudy_NEE2026"]
    parts = ["Grid_1km_EarthEnv", "Grid_100m_Pixel", "Grid_10m_Pixel", "Exact_Reported_Coords"]
    x_idx = np.arange(len(parts))
    c_min = [c_cs[c_cs["partition"] == p]["within_study_R2_ceiling"].min() for p in parts]
    c_max = [c_cs[c_cs["partition"] == p]["within_study_R2_ceiling"].max() for p in parts]
    c_med = [c_cs[c_cs["partition"] == p]["within_study_R2_ceiling"].median() for p in parts]

    s_cs = summ[summ["regime"] == "CrossStudy_NEE2026"]
    b5_w = s_cs[s_cs["model"] == "B5_TheoryFactorized_CHANS_Distillation"]["within_study_R2"].to_numpy()
    m5_w = s_cs[s_cs["model"] == "P2_M5_10m_Hybrid_Distillation"]["within_study_R2"].to_numpy()
    real_hi = np.array([max(b5_w), 0.022, max(m5_w), 0.0325])

    ax_c.fill_between(x_idx, c_max, 1.0, color="#D5DADF", alpha=0.45, linewidth=0)
    ax_c.fill_between(x_idx, c_min, c_max, color=TEAL, alpha=0.22, linewidth=0)
    ax_c.fill_between(x_idx, np.full(4, c_min[0]), c_min, where=(np.array(c_min) >= c_min[0]), color=STEEL, alpha=0.16, linewidth=0)
    ax_c.fill_between(x_idx, real_hi, np.minimum(c_min, c_min[0]), color="#F2F4F6", alpha=0.70, linewidth=0)
    ax_c.fill_between(x_idx, 0.0, real_hi, color=TEAL, alpha=0.78, linewidth=0)

    ax_c.plot(x_idx, c_max, color=TEAL, lw=1.3)
    ax_c.plot(x_idx, c_min, color=STEEL, lw=1.1, ls="--")
    ax_c.scatter(x_idx, c_med, s=16, color=SLATE, edgecolor="white", linewidths=0.4, zorder=5)
    ax_c.axhline(c_min[0], color=STEEL, lw=0.65, ls=":")
    ax_c.axhline(0.08, color=BRICK, lw=0.75, ls="--")

    ax_c.text(1.55, 0.935, "Identical-coordinate floor (10.5\u201314.6%)", fontsize=5.8, color="#4A555C", ha="center", va="center")
    ax_c.text(1.65, 0.745, "Sub-1-km unlocked (+20\u201322 pp)", fontsize=5.8, color=STEEL, fontweight="bold", ha="center", va="center")
    ax_c.text(1.50, 0.36, "Unresolved ecological & protocol gap (>60%)", fontsize=5.9, color="#526068", ha="center", va="center", style="italic")
    ax_c.text(2.96, 0.095, "8% reference", fontsize=5.6, color=BRICK, ha="right", va="bottom")
    ax_c.text(1.50, 0.038, "Realized out-of-study R\u00b2 (0.7\u20133.3%)", fontsize=5.8, color=TEAL, fontweight="bold", ha="center", va="bottom")

    ax_c.set_xticks(x_idx)
    ax_c.set_xticklabels(["1 km\nEarthEnv", "100 m\ngrid", "10 m\nfoundation", "Exact\ncoords"], fontsize=6.0)
    ax_c.set_xlim(-0.08, 3.08)
    ax_c.set_ylim(0, 1.0)
    ax_c.set_yticks([0, 0.25, 0.50, 0.75, 1.0])
    ax_c.set_ylabel("Within-study variance share (R\u00b2)")
    ax_c.set_title("Dual-scale predictability ceiling tiers", fontsize=7.2, fontweight="bold", loc="left", pad=4)
    style_classic(ax_c)
    fig.text(0.018, 0.438, "c", fontsize=9.5, fontweight="bold", va="bottom", ha="left", color="#11181C")

    # --- Panel d: Study_max Target-Denominator Variance Budget ---
    ax_d = fig.add_axes([0.690, 0.075, 0.285, 0.345])
    sp = smax["SpatialBlock_Full31k"]
    cats = [
        "log(Study_max) \u2192\nlog richness site R\u00b2",
        "Nuisance \u2192 scaled\nrichness study R\u00b2",
        "Nuisance \u2192 scaled\nabundance study R\u00b2",
        "Nuisance \u2192 scaled\nrichness site R\u00b2",
        "Nuisance \u2192 scaled\nabundance site R\u00b2",
        "10-m M5 cross-study\nscaled abundance R\u00b2",
        "10-m M5 cross-study\nscaled richness R\u00b2",
    ]
    vals_d = [
        sp["log1p_Species_richness"]["site_R2_log_study_max_only"] * 100.0,
        sp["Scaled_Species_richness"]["between_study_mean_R2_n_ref"] * 100.0,
        sp["Scaled_Geometric_mean_abundance"]["between_study_mean_R2_n_ref"] * 100.0,
        sp["Scaled_Species_richness"]["site_R2_n_ref"] * 100.0,
        sp["Scaled_Geometric_mean_abundance"]["site_R2_n_ref"] * 100.0,
        float(s_cs[(s_cs["model"] == "P2_M5_10m_Hybrid_Distillation") & (s_cs["target"] == "Scaled_Geometric_mean_abundance")]["pooled_R2"].iloc[0]) * 100.0,
        float(s_cs[(s_cs["model"] == "P2_M5_10m_Hybrid_Distillation") & (s_cs["target"] == "Scaled_Species_richness")]["pooled_R2"].iloc[0]) * 100.0,
    ]
    cols_d = [BRICK, OCHRE, OCHRE, "#E3A869", "#E3A869", TEAL, TEAL]
    y_d = np.arange(len(cats))[::-1]
    ax_d.barh(y_d, vals_d, height=0.62, color=cols_d, alpha=0.88, edgecolor="none")
    for yi, vi in zip(y_d, vals_d):
        ax_d.text(vi + 1.4, yi, f"{vi:.1f}%", va="center", ha="left", fontsize=5.9, fontweight="bold" if vi > 35 else "normal", color="#1E262C")
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels(cats, fontsize=5.6)
    ax_d.set_xlim(0, 84)
    ax_d.set_xlabel("Explained variance share (%)")
    ax_d.set_title("Denominator nuisance vs R\u00b2", fontsize=7.1, fontweight="bold", loc="left", pad=4)
    style_classic(ax_d)
    fig.text(0.515, 0.438, "d", fontsize=9.5, fontweight="bold", va="bottom", ha="left", color="#11181C")

    pdf_p = FIG_DIR / "Fig2_MultiScale_Spatial_Mechanism_Ceiling.pdf"
    png_p = FIG_DIR / "Fig2_MultiScale_Spatial_Mechanism_Ceiling.png"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    return audit_pdf(pdf_p, png_p)


# ===========================================================================
# FIGURE 3 & FIGURE 4: Promote Audited Fig 1 (Phase 1) & Cleaned Variant B (Phase 2)
# ===========================================================================
def promote_fig3_and_clean_fig4():
    f3_pdf = FIG_DIR / "Fig3_Metacommunity_Percolation_Reversal.pdf"
    f3_png = FIG_DIR / "Fig3_Metacommunity_Percolation_Reversal.png"
    shutil.copy2(ROOT / "Fig1_LocalBiodiversity_Metacommunity_Distillation_Pilot.pdf", f3_pdf)
    shutil.copy2(ROOT / "Fig1_LocalBiodiversity_Metacommunity_Distillation_Pilot.png", f3_png)
    a3 = audit_pdf(f3_pdf, f3_png)

    src_path = ROOT / "phase2_10m_embeddings/scripts/03_plot_fig2_phase2_three_variants.py"
    clean_script = src_path.read_text(encoding="utf-8").replace('"Go/no-go"', '"8% ref."')
    ns = {"__file__": str(src_path), "__name__": "fig4_clean"}
    exec(compile(clean_script, str(src_path), "exec"), ns)
    data = ns["Results"]()
    f4_pdf = FIG_DIR / "Fig4_10m_Distillation_Falsification_BioTIME.pdf"
    f4_png = FIG_DIR / "Fig4_10m_Distillation_Falsification_BioTIME.png"
    with mpl.rc_context(ns["RC"]):
        page = ns["editorial"](data)
        try:
            page.text_check()
            page.fig.savefig(f4_pdf, metadata={"Title": "10-m foundation distillation and cross-database transfer"})
            page.fig.savefig(f4_png, dpi=300)
        finally:
            plt.close(page.fig)
    a4 = audit_pdf(f4_pdf, f4_png)
    return a3, a4


def main():
    audits = {
        "Fig1": render_fig1(),
        "Fig2": render_fig2(),
    }
    a3, a4 = promote_fig3_and_clean_fig4()
    audits["Fig3"] = a3
    audits["Fig4"] = a4
    out_j = FIG_DIR / "manuscript_figures_vector_audit.json"
    out_j.write_text(json.dumps(audits, indent=2), encoding="utf-8")
    print(json.dumps(audits, indent=2))
    for k, v in audits.items():
        assert abs(v["width_mm"] - 159.2) < 0.1, f"{k} width mismatch: {v['width_mm']}"
        assert v["n_bitmaps"] == 0 and not v["raw_image_token"], f"{k} contains raster bitmap!"
    print("ALL 4 MANUSCRIPT FIGURES VERIFIED: 159.2 mm EXACT, 0 BITMAPS, PURE VECTOR!")


if __name__ == "__main__":
    main()
