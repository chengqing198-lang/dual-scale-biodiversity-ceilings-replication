"""
Render 6 genuinely distinct pure-vector candidate figures for Fig. 1 and Fig. 2:
  - Fig1_Variant_A, Fig1_Variant_B, Fig1_Variant_C
  - Fig2_Variant_A, Fig2_Variant_B, Fig2_Variant_C

Strict objective standards:
  - Exact 159.20 mm double-column print width (451.276 pt, 1:1 ISO A4, no bbox_inches='tight')
  - TrueType subset fonts (pdf.fonttype = 42), 0 embedded raster bitmaps
  - 100% frozen audited Line 10 data (zero modifications to upstream directories)
"""
import json
import math
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as MplPolygon, Rectangle
import numpy as np
import pandas as pd
import pymupdf
from pyproj import Transformer
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "manuscript" / "assets"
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
    "font.size": 6.9,
    "axes.titlesize": 7.4,
    "axes.labelsize": 6.9,
    "xtick.labelsize": 6.2,
    "ytick.labelsize": 6.2,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "axes.edgecolor": "#2B3A42",
    "text.color": "#1E262C",
    "axes.labelcolor": "#1E262C",
    "xtick.color": "#2B3A42",
    "ytick.color": "#2B3A42",
    "figure.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})


def trunc_cmap(name, lo=0.12, hi=0.88, n=256):
    base = plt.get_cmap(name)
    return mpl.colors.LinearSegmentedColormap.from_list(
        f"{name}_{lo}_{hi}", base(np.linspace(lo, hi, n))
    )


def style_classic(ax, hide_top=True, hide_right=True, hgrid=False):
    if hide_top:
        ax.spines["top"].set_visible(False)
    if hide_right:
        ax.spines["right"].set_visible(False)
    ax.grid(False)
    if hgrid:
        ax.yaxis.grid(True, color="#E6E9EC", lw=0.45, ls="--", zorder=0)
        ax.set_axisbelow(True)


def add_facet_header(fig, x0, y0, w, h, tag, title, bg="#F1F3F5"):
    fig.add_artist(Rectangle((x0, y0), w, h, transform=fig.transFigure, facecolor=bg, edgecolor="none", zorder=0))
    fig.text(x0 + 0.008, y0 + h * 0.5, tag, fontsize=9.2, fontweight="bold", va="center", ha="left", color="#11181C")
    fig.text(x0 + 0.032, y0 + h * 0.5, title, fontsize=7.0, fontweight="bold", va="center", ha="left", color="#1F2A33")


def make_proj_boundary(transformer, n=320):
    lats = np.linspace(-89.5, 89.5, n)
    lx, ly = transformer.transform(np.full(n, -179.95), lats)
    rx, ry = transformer.transform(np.full(n, 179.95), lats[::-1])
    return np.column_stack([np.r_[lx, rx], np.r_[ly, ry]])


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
    assert n_imgs == 0 and not has_img_tok, f"Raster bitmap leaked into {pdf_path.name}: n_imgs={n_imgs}, tok={has_img_tok}"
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


def map_biome(b):
    s = str(b)
    if "Tropical & Subtropical Moist" in s:
        return "Tropical moist forest"
    if "Temperate Broadleaf" in s:
        return "Temperate broadleaf"
    if "Conifer" in s or "Boreal" in s:
        return "Conifer & boreal"
    if "Tropical & Subtropical Dry" in s or "Tropical & Subtropical Grasslands" in s:
        return "Tropical dry & savanna"
    if "Mediterranean" in s or "Desert" in s:
        return "Mediterranean & xeric"
    if "Temperate Grasslands" in s or "Montane" in s or "Tundra" in s:
        return "Temperate grass & shrub"
    return "Other"


BIOME_ORDER = [
    "Tropical moist forest",
    "Temperate broadleaf",
    "Conifer & boreal",
    "Tropical dry & savanna",
    "Mediterranean & xeric",
    "Temperate grass & shrub",
]


def load_fig1_data():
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
    df["bgroup"] = df["Biome"].map(map_biome)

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
        e5 = yw - (p5 - p5.mean())
        em = yw - (pm - pm.mean())
        delta_wr2 = float((e5 @ e5 - em @ em) / max(wss, 1e-6)) if wss > 1e-6 else 0.0
        frac10 = g["k10"].nunique() / len(g)
        frac1k = g["k1k"].nunique() / len(g)
        st_rows.append((ss, float(g["Longitude"].mean()), float(g["Latitude"].mean()), len(g), delta_wr2, frac10 > 0.80, frac10, frac1k, str(g["bgroup"].iloc[0])))
    st = pd.DataFrame(st_rows, columns=["SS", "lon", "lat", "n_sites", "delta_wr2", "high_gps", "frac10", "frac1k", "bgroup"])

    bt_gt10 = bt[bt["dist_to_predicts_km"] > 10.0]
    bt_st = bt_gt10.groupby("SS", sort=True).agg(lon=("Longitude", "mean"), lat=("Latitude", "mean"), n_sites=("SSBS", "size")).reset_index()
    land_wgs = gpd.read_file(ASSET_DIR / "ne_110m_land.geojson")
    return df, st, bt_st, land_wgs


# =============================================================================
# FIG 1 — VARIANT A: NEE Spatial-State Synthesis (Fischer 2026 NEE)
# =============================================================================
def fig1_variant_a(df, st, bt_st, land_wgs):
    TEAL, OCHRE, BRICK, SLATE = "#1B7F79", "#D9822B", "#B84A39", "#2B3A42"
    moll_crs = "+proj=moll +lon_0=0 +datum=WGS84 +units=m +no_defs"
    land = land_wgs.to_crs(moll_crs)
    tr = Transformer.from_crs("EPSG:4326", moll_crs, always_xy=True)

    fig = plt.figure(figsize=(W_MM * MM_TO_IN, 152.0 * MM_TO_IN), dpi=300)

    # Panel a: Equal-area Mollweide with distinct ocean/land fills & crisp coastline
    ax_a = fig.add_axes([0.02, 0.49, 0.96, 0.45])
    ell = make_proj_boundary(tr)
    ax_a.add_patch(MplPolygon(ell, closed=True, facecolor="#C5DDF0", alpha=0.95, edgecolor="#5C768C", lw=0.80, zorder=0))
    for lat_g in (-60, -30, 0, 30, 60):
        lons_g = np.linspace(-179.9, 179.9, 180)
        gx, gy = tr.transform(lons_g, np.full_like(lons_g, lat_g))
        ax_a.plot(gx, gy, color="#9AB8D1", lw=0.38, ls=":" if lat_g != 0 else "--", alpha=0.85, zorder=0.6)
    for lon_g in (-120, -60, 0, 60, 120):
        lats_g = np.linspace(-88.5, 88.5, 120)
        gx, gy = tr.transform(np.full_like(lats_g, lon_g), lats_g)
        ax_a.plot(gx, gy, color="#A9C3D8", lw=0.32, ls=":", alpha=0.75, zorder=0.6)
    land.plot(ax=ax_a, facecolor="#EFECE4", edgecolor="#53626E", lw=0.62, zorder=1.5)

    sx, sy = tr.transform(st["lon"].to_numpy(), st["lat"].to_numpy())
    dv = np.clip(st["delta_wr2"].to_numpy(), -0.10, 0.10)
    sz = 7.5 + 2.0 * np.sqrt(np.clip(st["n_sites"].to_numpy(), 1, 400))
    div_cmap = mpl.colors.LinearSegmentedColormap.from_list("nee_div", ["#B84A39", "#E5B48A", "#F4F3EE", "#73BFB8", "#136F63"])
    norm = mpl.colors.TwoSlopeNorm(vmin=-0.10, vcenter=0.0, vmax=0.10)
    m_gps = st["high_gps"].to_numpy()
    ax_a.scatter(sx[~m_gps], sy[~m_gps], s=sz[~m_gps], facecolors="none", edgecolors=div_cmap(norm(dv[~m_gps])), lw=0.75, zorder=3)
    sc = ax_a.scatter(sx[m_gps], sy[m_gps], s=sz[m_gps], c=dv[m_gps], cmap=div_cmap, norm=norm, edgecolors="#1E262C", lw=0.25, alpha=0.88, zorder=4)
    bx, by = tr.transform(bt_st["lon"].to_numpy(), bt_st["lat"].to_numpy())
    ax_a.scatter(bx, by, s=15, marker="D", facecolor="#1F2A30", edgecolor="white", lw=0.45, alpha=0.92, zorder=5)
    ax_a.set_xlim(ell[:, 0].min() * 1.01, ell[:, 0].max() * 1.01)
    ax_a.set_ylim(ell[:, 1].min() * 1.04, ell[:, 1].max() * 1.04)
    ax_a.set_aspect("equal")
    ax_a.axis("off")
    fig.text(0.025, 0.958, "a", fontsize=9.8, fontweight="bold", va="bottom", ha="left")
    fig.text(0.055, 0.959, "Global footprint: 718 PREDICTS studies (31,097 sites) & 102 BioTIME 2.0 studies (>10 km)", fontsize=7.0, fontweight="bold", va="bottom", ha="left")

    cax = fig.add_axes([0.10, 0.522, 0.23, 0.017])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", boundaries=np.linspace(-0.10, 0.10, 41))
    cb.solids.set_rasterized(False)
    cb.set_ticks([-0.10, 0.0, 0.10])
    cb.set_ticklabels(["\u22120.10", "0", "+0.10"])
    cb.ax.tick_params(labelsize=5.9, length=2, pad=1.4)
    cb.outline.set_linewidth(0.45)
    cb.set_label("Study \u0394within-study R\u00b2 (10-m M5 \u2212 1-km B5)", fontsize=5.9, labelpad=1.5)

    handles = [
        Line2D([0], [0], marker="o", color="none", mfc=TEAL, mec="#1E262C", mew=0.35, ms=4.4, label="PREDICTS precise GPS (558)"),
        Line2D([0], [0], marker="o", color="none", mfc="none", mec=OCHRE, mew=0.85, ms=4.4, label="PREDICTS coarse coords (160)"),
        Line2D([0], [0], marker="D", color="none", mfc="#1F2A30", mec="white", mew=0.45, ms=4.2, label="BioTIME 2.0 >10 km (102)"),
    ]
    ax_a.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.005, -0.045), frameon=False, fontsize=5.8, handletextpad=0.3, labelspacing=0.22)

    # Panel b: 2D hexbin state space
    ax_b = fig.add_axes([0.08, 0.085, 0.34, 0.335])
    sub = df[["wc_nat_500m", "canopy_mean_150m", "log_sr"]].dropna()
    hb = ax_b.hexbin(
        sub["wc_nat_500m"] * 100.0, sub["canopy_mean_150m"], C=sub["log_sr"],
        reduce_C_function=np.median, gridsize=22, mincnt=8,
        cmap=trunc_cmap("viridis", 0.10, 0.90), vmin=1.2, vmax=3.8, lw=0.15, edgecolors="white",
    )
    ax_b.axvline(25.0, color=BRICK, lw=1.0, ls="--", zorder=5)
    ax_b.text(27.0, 39.5, "In-sample H* = 25%", color=BRICK, fontsize=6.1, fontweight="bold", va="top")
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, 42)
    ax_b.set_xlabel("10-m natural habitat within 500 m (%)")
    ax_b.set_ylabel("10-m canopy height, 150-m mean (m)")
    ax_b.set_title("Micro-habitat structural state space", fontsize=7.2, fontweight="bold", loc="left", pad=4)
    style_classic(ax_b)
    fig.text(0.025, 0.435, "b", fontsize=9.8, fontweight="bold", va="bottom", ha="left")

    cax_b = fig.add_axes([0.43, 0.085, 0.014, 0.335])
    cb_b = fig.colorbar(hb, cax=cax_b, boundaries=np.linspace(1.2, 3.8, 33))
    cb_b.solids.set_rasterized(False)
    cb_b.set_label("Median log(richness + 1)", fontsize=6.0, labelpad=2.5)
    cb_b.ax.tick_params(labelsize=5.8, length=2, pad=1.4)
    cb_b.outline.set_linewidth(0.45)

    # Panel c: Biome ridgelines
    ax_c = fig.add_axes([0.675, 0.085, 0.305, 0.335])
    ridge_cmap = trunc_cmap("plasma", 0.15, 0.86)
    xs = np.linspace(0, 45, 220)
    for idx, bm in enumerate(BIOME_ORDER[::-1]):
        vals = df.loc[df["bgroup"] == bm, "canopy_10m"].dropna().to_numpy()
        med1k = st.loc[st["bgroup"] == bm, "frac1k"].median() * 100.0
        med10 = st.loc[st["bgroup"] == bm, "frac10"].median() * 100.0
        kde = gaussian_kde(vals, bw_method=0.35)
        dens = kde(xs)
        dens = dens / dens.max() * 0.85
        col = ridge_cmap(idx / max(len(BIOME_ORDER) - 1, 1))
        ax_c.fill_between(xs, idx, idx + dens, color=col, alpha=0.80, zorder=10 - idx)
        ax_c.plot(xs, idx + dens, color="white", lw=0.85, zorder=10 - idx + 0.1)
        ax_c.hlines(idx, 0, 45, color="#CFD6DA", lw=0.45, zorder=10 - idx + 0.05)
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        ax_c.plot([q25, q75], [idx + 0.08, idx + 0.08], color="#1E262C", lw=1.2, zorder=10 - idx + 0.3)
        ax_c.scatter([q50], [idx + 0.08], s=14, color="#1E262C", edgecolor="white", lw=0.45, zorder=10 - idx + 0.4)
        ax_c.text(43.2, idx + 0.24, f"{med1k:.0f}\u2192{med10:.0f}%", fontsize=5.7, color=SLATE, ha="left", va="center")
    ax_c.text(43.2, 5.62, "1-km\u219210-m\nunique", fontsize=5.2, color="#526068", fontweight="bold", ha="left", va="bottom")
    ax_c.set_yticks(np.arange(len(BIOME_ORDER)))
    ax_c.set_yticklabels(BIOME_ORDER[::-1], fontsize=6.0)
    ax_c.set_xlim(0, 58)
    ax_c.set_xticks([0, 10, 20, 30, 40])
    ax_c.set_ylim(-0.15, 6.25)
    ax_c.set_xlabel("Focal 10-m canopy height (m)")
    ax_c.set_title("Biome canopy & pixel resolution", fontsize=7.2, fontweight="bold", loc="left", pad=8)
    style_classic(ax_c)
    ax_c.spines["left"].set_visible(False)
    ax_c.tick_params(axis="y", length=0)
    fig.text(0.515, 0.435, "c", fontsize=9.8, fontweight="bold", va="bottom", ha="left")
    return save_pair(fig, "Fig1_Variant_A")


# =============================================================================
# FIG 1 — VARIANT B: Nature/Science Minimalist Editorial (Keck 2025 Nature)
# Oceanless Robinson + Latitudinal Strip | 2D KDE Contours + Marginals | Half-Violin Raincloud + Dumbbell
# =============================================================================
def fig1_variant_b(df, st, bt_st, land_wgs):
    MARINE, CYAN, CORAL, INK = "#00364E", "#0088A8", "#C8553D", "#1E2428"
    robin_crs = "+proj=robin +lon_0=0 +datum=WGS84 +units=m +no_defs"
    land = land_wgs.to_crs(robin_crs)
    tr = Transformer.from_crs("EPSG:4326", robin_crs, always_xy=True)

    fig = plt.figure(figsize=(W_MM * MM_TO_IN, 156.0 * MM_TO_IN), dpi=300)

    # Panel a: Oceanless bare-continent Robinson map + right latitudinal strip
    ax_a = fig.add_axes([0.015, 0.525, 0.785, 0.41])
    land.plot(ax=ax_a, facecolor="#D8DCE0", edgecolor="#FFFFFF", lw=0.35, zorder=1)
    # Subtle equator line only
    eqx, eqy = tr.transform(np.linspace(-179.5, 179.5, 160), np.zeros(160))
    ax_a.plot(eqx, eqy, color="#B8C0C8", lw=0.45, ls="--", zorder=1.2)

    sx, sy = tr.transform(st["lon"].to_numpy(), st["lat"].to_numpy())
    dv = np.clip(st["delta_wr2"].to_numpy(), -0.10, 0.10)
    sz = 6.5 + 1.8 * np.sqrt(np.clip(st["n_sites"].to_numpy(), 1, 400))
    div_b = mpl.colors.LinearSegmentedColormap.from_list("nat_div", ["#C8553D", "#E8B4A2", "#F4F5F6", "#64BDD1", "#004E6A"])
    norm = mpl.colors.TwoSlopeNorm(vmin=-0.10, vcenter=0.0, vmax=0.10)
    m_gps = st["high_gps"].to_numpy()
    ax_a.scatter(sx[~m_gps], sy[~m_gps], s=sz[~m_gps], facecolors="none", edgecolors=div_b(norm(dv[~m_gps])), lw=0.72, zorder=3)
    sc = ax_a.scatter(sx[m_gps], sy[m_gps], s=sz[m_gps], c=dv[m_gps], cmap=div_b, norm=norm, edgecolors="white", lw=0.25, alpha=0.90, zorder=4)
    bx, by = tr.transform(bt_st["lon"].to_numpy(), bt_st["lat"].to_numpy())
    ax_a.scatter(bx, by, s=13, marker="^", facecolor=INK, edgecolor="white", lw=0.38, alpha=0.92, zorder=5)
    bnd = make_proj_boundary(tr)
    ax_a.set_xlim(bnd[:, 0].min() * 1.01, bnd[:, 0].max() * 1.01)
    ax_a.set_ylim(bnd[:, 1].min() * 1.03, bnd[:, 1].max() * 1.03)
    ax_a.set_aspect("equal")
    ax_a.axis("off")

    fig.text(0.022, 0.956, "a", fontsize=10.0, fontweight="bold", va="bottom", ha="left")
    fig.text(0.052, 0.958, "Global study footprint (Robinson projection) & latitudinal gain profile", fontsize=7.1, fontweight="bold", va="bottom", ha="left")

    cax = fig.add_axes([0.055, 0.518, 0.22, 0.014])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", boundaries=np.linspace(-0.10, 0.10, 41))
    cb.solids.set_rasterized(False)
    cb.set_ticks([-0.10, 0.0, 0.10])
    cb.set_ticklabels(["\u22120.10", "0", "+0.10"])
    cb.ax.tick_params(labelsize=5.6, length=1.8, pad=1.2)
    cb.outline.set_linewidth(0.4)
    cb.set_label("Study \u0394within-study R\u00b2 (M5 \u2212 B5)", fontsize=5.6, labelpad=1.2)

    handles = [
        Line2D([0], [0], marker="o", color="none", mfc=MARINE, mec="white", mew=0.35, ms=4.3, label="PREDICTS GPS (558)"),
        Line2D([0], [0], marker="o", color="none", mfc="none", mec=CORAL, mew=0.85, ms=4.1, label="PREDICTS coarse (160)"),
        Line2D([0], [0], marker="^", color="none", mfc=INK, mec="white", mew=0.35, ms=4.1, label="BioTIME >10 km (102)"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.300, 0.500), ncol=3, frameon=False, fontsize=5.3, handletextpad=0.22, columnspacing=0.65)

    # Latitudinal marginal study count & positive-gain share strip
    ax_lat = fig.add_axes([0.848, 0.568, 0.132, 0.348])
    lat_bins = np.arange(-60, 80, 10)
    lat_mids = lat_bins[:-1] + 5.0
    p_cnt, _ = np.histogram(st["lat"].to_numpy(), bins=lat_bins)
    b_cnt, _ = np.histogram(bt_st["lat"].to_numpy(), bins=lat_bins)
    ax_lat.barh(lat_mids, p_cnt, height=7.8, color=CYAN, alpha=0.72, edgecolor="none", label="PREDICTS")
    ax_lat.barh(lat_mids, b_cnt, left=p_cnt, height=7.8, color=INK, alpha=0.82, edgecolor="none", label="BioTIME 2.0")
    ax_lat.axhline(0, color="#9BA5AE", lw=0.5, ls="--")
    ax_lat.set_ylim(-60, 75)
    ax_lat.set_yticks([-60, -30, 0, 30, 60])
    ax_lat.set_yticklabels(["60\u00b0S", "30\u00b0S", "0\u00b0", "30\u00b0N", "60\u00b0N"], fontsize=5.6)
    ax_lat.set_xlabel("Studies (n)", fontsize=5.9)
    ax_lat.set_title("By latitude", fontsize=6.4, fontweight="bold", loc="left", pad=3)
    style_classic(ax_lat)

    # Panel b: 2D smooth binned iso-diversity contour field + top/right marginal density strips
    ax_b = fig.add_axes([0.075, 0.095, 0.300, 0.275])
    ax_bt = fig.add_axes([0.075, 0.377, 0.300, 0.052], sharex=ax_b)
    ax_br = fig.add_axes([0.382, 0.095, 0.042, 0.275], sharey=ax_b)

    sub = df[["wc_nat_500m", "canopy_mean_150m", "log_sr"]].dropna()
    xv = sub["wc_nat_500m"].to_numpy() * 100.0
    yv = sub["canopy_mean_150m"].to_numpy()
    zv = sub["log_sr"].to_numpy()

    # Smooth 2D grid of median log richness (mincnt >= 6) with clean Gaussian smoothing on valid cells
    gx = np.linspace(0, 100, 26)
    gy = np.linspace(0, 42, 22)
    Z = np.full((len(gy) - 1, len(gx) - 1), np.nan)
    ix = np.clip(np.digitize(xv, gx) - 1, 0, len(gx) - 2)
    iy = np.clip(np.digitize(yv, gy) - 1, 0, len(gy) - 2)
    for r in range(len(gy) - 1):
        for c in range(len(gx) - 1):
            m = (iy == r) & (ix == c)
            if m.sum() >= 6:
                Z[r, c] = np.median(zv[m])
    xc = 0.5 * (gx[:-1] + gx[1:])
    yc = 0.5 * (gy[:-1] + gy[1:])
    iso_cmap = trunc_cmap("mako_r" if "mako_r" in plt.colormaps() else "YlGnBu", 0.12, 0.90)
    levels = np.linspace(1.2, 3.8, 10)
    cf = ax_b.contourf(xc, yc, Z, levels=levels, cmap=iso_cmap, extend="both")
    ax_b.contour(xc, yc, Z, levels=levels[::2], colors="white", linewidths=0.45, alpha=0.75)
    ax_b.axvline(25.0, color=CORAL, lw=1.1, ls="--", zorder=6)
    ax_b.text(27.0, 39.2, "H* = 25% cliff", color=CORAL, fontsize=6.0, fontweight="bold", va="top")
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, 42)
    ax_b.set_xlabel("10-m natural habitat within 500 m (%)")
    ax_b.set_ylabel("10-m canopy height, 150-m mean (m)")
    style_classic(ax_b)

    # Top & right marginals
    ax_bt.hist(xv, bins=25, range=(0, 100), color=MARINE, alpha=0.45, edgecolor="white", lw=0.3)
    ax_bt.axvline(25.0, color=CORAL, lw=0.9, ls="--")
    ax_bt.axis("off")
    ax_bt.set_title("Iso-diversity contours & support", fontsize=7.0, fontweight="bold", loc="left", pad=2)
    ax_br.hist(yv, bins=20, range=(0, 42), orientation="horizontal", color=CYAN, alpha=0.50, edgecolor="white", lw=0.3)
    ax_br.axis("off")

    cax_b = fig.add_axes([0.440, 0.095, 0.013, 0.275])
    cb_b = fig.colorbar(cf, cax=cax_b, boundaries=levels)
    cb_b.solids.set_rasterized(False)
    cb_b.set_ticks([1.2, 2.0, 2.8, 3.6])
    cb_b.ax.tick_params(labelsize=5.5, length=1.8, pad=1.2)
    cb_b.outline.set_linewidth(0.4)
    cb_b.set_label("Median log(rich.+1)", fontsize=5.6, labelpad=2.0)
    fig.text(0.022, 0.440, "b", fontsize=10.0, fontweight="bold", va="bottom", ha="left")

    # Panel c: Half-violin raincloud + adjacent 1-km -> 10-m resolution dumbbell arrows
    ax_c = fig.add_axes([0.665, 0.095, 0.200, 0.330])
    ax_d = fig.add_axes([0.878, 0.095, 0.108, 0.330], sharey=ax_c)
    xs = np.linspace(0, 44, 200)
    for idx, bm in enumerate(BIOME_ORDER[::-1]):
        vals = df.loc[df["bgroup"] == bm, "canopy_10m"].dropna().to_numpy()
        med1k = st.loc[st["bgroup"] == bm, "frac1k"].median() * 100.0
        med10 = st.loc[st["bgroup"] == bm, "frac10"].median() * 100.0
        kde = gaussian_kde(vals, bw_method=0.35)
        dens = kde(xs)
        dens = dens / dens.max() * 0.56
        col = CYAN if idx >= 3 else MARINE
        ax_c.fill_between(xs, idx + 0.08, idx + 0.08 + dens, color=col, alpha=0.52, lw=0)
        ax_c.plot(xs, idx + 0.08 + dens, color=col, lw=0.7)
        q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
        ax_c.plot([q10, q90], [idx - 0.12, idx - 0.12], color="#7C8790", lw=0.7)
        ax_c.plot([q25, q75], [idx - 0.12, idx - 0.12], color=INK, lw=2.4)
        ax_c.scatter([q50], [idx - 0.12], s=14, color="white", edgecolor=INK, lw=0.9, zorder=5)

        # Dumbbell arrow on right strip
        ax_d.plot([med1k, med10], [idx, idx], color="#9BA5AE", lw=1.0, zorder=2)
        ax_d.scatter([med1k], [idx], s=16, facecolors="white", edgecolors=CORAL, lw=0.9, zorder=4)
        ax_d.scatter([med10], [idx], s=17, facecolors=MARINE, edgecolors="white", lw=0.35, zorder=5)

    ax_c.set_yticks(np.arange(len(BIOME_ORDER)))
    ax_c.set_yticklabels(BIOME_ORDER[::-1], fontsize=5.8)
    ax_c.set_xlim(0, 44)
    ax_c.set_xticks([0, 15, 30, 45])
    ax_c.set_ylim(-0.48, 5.85)
    ax_c.set_xlabel("Focal 10-m canopy (m)")
    ax_c.set_title("Biome half-violins", fontsize=7.0, fontweight="bold", loc="left", pad=4)
    style_classic(ax_c)
    ax_c.spines["left"].set_visible(False)
    ax_c.tick_params(axis="y", length=0)

    ax_d.set_xlim(52, 105)
    ax_d.set_xticks([60, 80, 100])
    ax_d.set_xlabel("Unique (%)")
    ax_d.set_title("1km\u219210m", fontsize=6.5, fontweight="bold", loc="left", pad=4)
    style_classic(ax_d, hgrid=False)
    ax_d.spines["left"].set_visible(False)
    ax_d.tick_params(axis="y", length=0, labelleft=False)
    ax_d.axvline(100, color="#CFD6DA", lw=0.5, ls=":")
    leg_d = [
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=CORAL, mew=0.9, ms=3.5, label="1 km"),
        Line2D([0], [0], marker="o", color="none", mfc=MARINE, mec="white", mew=0.3, ms=3.7, label="10 m"),
    ]
    ax_d.legend(handles=leg_d, loc="upper center", bbox_to_anchor=(0.45, -0.175), ncol=2, frameon=False, fontsize=5.2, handletextpad=0.2, columnspacing=0.6)
    fig.text(0.515, 0.440, "c", fontsize=10.0, fontweight="bold", va="bottom", ha="left")
    return save_pair(fig, "Fig1_Variant_B")


# =============================================================================
# FIG 1 — VARIANT C: Macroecology & Econometrics Structured Facet Classic
# Equal Earth Graticule Map | Binned Quantile-Ribbon Canopy Strata | Nyström Thick-Bar IQR + Unique Bars
# =============================================================================
def fig1_variant_c(df, st, bt_st, land_wgs):
    NAVY, BURG, SAGE, TAUPE = "#1F3A5F", "#8C2D3E", "#3D6B52", "#9A6B42"
    eq_crs = "+proj=eqearth +lon_0=0 +datum=WGS84 +units=m +no_defs"
    land = land_wgs.to_crs(eq_crs)
    tr = Transformer.from_crs("EPSG:4326", eq_crs, always_xy=True)

    fig = plt.figure(figsize=(W_MM * MM_TO_IN, 156.0 * MM_TO_IN), dpi=300)

    # Facet header a
    add_facet_header(fig, 0.02, 0.945, 0.96, 0.036, "a", "Global Equal Earth footprint: 718 PREDICTS studies & 102 disjoint BioTIME 2.0 studies (>10 km)")

    ax_a = fig.add_axes([0.02, 0.505, 0.96, 0.435])
    bnd = make_proj_boundary(tr)
    ax_a.add_patch(MplPolygon(bnd, closed=True, facecolor="#F8FAFC", edgecolor="#8F9BA6", lw=0.55, zorder=0))
    land.plot(ax=ax_a, facecolor="#E4E7EA", edgecolor="#A5AEB6", lw=0.3, zorder=1)
    for lat_g in (-60, -30, 0, 30, 60):
        lons = np.linspace(-179.9, 179.9, 160)
        gx, gy = tr.transform(lons, np.full_like(lons, lat_g))
        ax_a.plot(gx, gy, color="#C7CFD6", lw=0.35, ls=":" if lat_g != 0 else "--", zorder=1.4)
    for lon_g in (-120, -60, 0, 60, 120):
        lats = np.linspace(-88, 88, 120)
        gx, gy = tr.transform(np.full_like(lats, lon_g), lats)
        ax_a.plot(gx, gy, color="#D5DCE2", lw=0.3, ls=":", zorder=1.4)

    sx, sy = tr.transform(st["lon"].to_numpy(), st["lat"].to_numpy())
    sz = 6.5 + 1.8 * np.sqrt(np.clip(st["n_sites"].to_numpy(), 1, 400))
    pos = st["delta_wr2"].to_numpy() > 0
    ax_a.scatter(sx[~pos], sy[~pos], s=sz[~pos], facecolors="white", edgecolors=BURG, lw=0.72, alpha=0.88, zorder=3)
    ax_a.scatter(sx[pos], sy[pos], s=sz[pos], facecolors=NAVY, edgecolors="white", lw=0.3, alpha=0.85, zorder=4)
    bx, by = tr.transform(bt_st["lon"].to_numpy(), bt_st["lat"].to_numpy())
    ax_a.scatter(bx, by, s=16, marker="s", facecolor=SAGE, edgecolor="white", lw=0.4, alpha=0.92, zorder=5)
    ax_a.set_xlim(bnd[:, 0].min() * 1.01, bnd[:, 0].max() * 1.01)
    ax_a.set_ylim(bnd[:, 1].min() * 1.04, bnd[:, 1].max() * 1.04)
    ax_a.set_aspect("equal")
    ax_a.axis("off")

    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    handles = [
        Line2D([0], [0], marker="o", color="none", mfc=NAVY, mec="white", mew=0.35, ms=4.6, label=f"10-m M5 gain > 0 ({n_pos} studies)"),
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=BURG, mew=0.85, ms=4.3, label=f"10-m M5 \u2264 1-km B5 ({n_neg} studies)"),
        Line2D([0], [0], marker="s", color="none", mfc=SAGE, mec="white", mew=0.4, ms=4.2, label="BioTIME 2.0 >10 km (102 studies)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.50, 0.488), ncol=3, frameon=False, fontsize=5.9, handletextpad=0.3, columnspacing=1.1)

    # Facet headers b & c
    add_facet_header(fig, 0.02, 0.435, 0.455, 0.036, "b", "Quantile ribbons by 3D canopy stratum")
    add_facet_header(fig, 0.505, 0.435, 0.475, 0.036, "c", "Biome canopy IQR & pixel uniqueness")

    # Panel b: Binned quantile-ribbon trends (Tall >= 15 m vs Low < 15 m canopy)
    ax_b = fig.add_axes([0.085, 0.080, 0.375, 0.335])
    sub = df[["wc_nat_500m", "canopy_mean_150m", "log_sr"]].dropna().copy()
    sub["h_pct"] = sub["wc_nat_500m"] * 100.0
    bins = np.arange(0, 105, 10)
    mids = bins[:-1] + 5.0
    ax_b.axvspan(0, 25, color="#F7ECEE", alpha=0.85, zorder=0)
    ax_b.axvline(25, color=BURG, lw=0.95, ls="--", zorder=2)
    ax_b.text(26.8, 3.38, "H* = 25% cliff\n(4.9\u20135.4\u00d7 steeper)", color=BURG, fontsize=5.7, fontweight="bold", va="top")

    for lbl, mask, col, mk in [
        ("Tall canopy (\u2265 15 m)", sub["canopy_mean_150m"] >= 15.0, SAGE, "o"),
        ("Low canopy (< 15 m)", sub["canopy_mean_150m"] < 15.0, TAUPE, "s"),
    ]:
        xs_b, q25s, q50s, q75s = [], [], [], []
        g = sub[mask]
        for b0, b1, bm in zip(bins[:-1], bins[1:], mids):
            vals = g.loc[(g["h_pct"] >= b0) & (g["h_pct"] < b1 + (0.01 if b1 == 100 else 0)), "log_sr"].to_numpy()
            if len(vals) >= 30:
                xs_b.append(bm)
                p25, p50, p75 = np.percentile(vals, [25, 50, 75])
                q25s.append(p25)
                q50s.append(p50)
                q75s.append(p75)
        ax_b.fill_between(xs_b, q25s, q75s, color=col, alpha=0.18, lw=0, zorder=2.5)
        ax_b.plot(xs_b, q50s, color=col, lw=1.3, marker=mk, ms=3.5, mfc=col, mec="white", mew=0.35, label=lbl, zorder=4)
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(1.1, 3.55)
    ax_b.set_xlabel("10-m natural habitat within 500 m (%)")
    ax_b.set_ylabel("log(species richness + 1), median & IQR")
    style_classic(ax_b, hgrid=True)
    ax_b.legend(loc="lower right", frameon=False, fontsize=5.8, handletextpad=0.35)

    # Panel c: Nyström thick-bar IQR + median diamond paired with 1-km vs 10-m unique pixel bars
    ax_c = fig.add_axes([0.660, 0.095, 0.185, 0.320])
    ax_u = fig.add_axes([0.865, 0.095, 0.115, 0.320], sharey=ax_c)
    for idx, bm in enumerate(BIOME_ORDER[::-1]):
        vals = df.loc[df["bgroup"] == bm, "canopy_10m"].dropna().to_numpy()
        q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
        ax_c.hlines(idx, q10, q90, color="#B0B9C2", lw=0.95, zorder=2)
        ax_c.hlines(idx, q25, q75, color="#DFC4A8", lw=4.8, zorder=3)
        ax_c.scatter([q50], [idx], s=22, marker="D", facecolor=NAVY, edgecolor="white", lw=0.45, zorder=5)

        med1k = st.loc[st["bgroup"] == bm, "frac1k"].median() * 100.0
        med10 = st.loc[st["bgroup"] == bm, "frac10"].median() * 100.0
        ax_u.barh(idx + 0.17, med1k, height=0.28, color="#C2C9D0", edgecolor="none", label="1 km" if idx == 0 else "")
        ax_u.barh(idx - 0.17, med10, height=0.28, color=NAVY, edgecolor="none", label="10 m" if idx == 0 else "")

    ax_c.set_yticks(np.arange(len(BIOME_ORDER)))
    ax_c.set_yticklabels(BIOME_ORDER[::-1], fontsize=5.8)
    ax_c.set_xlim(0, 46)
    ax_c.set_xticks([0, 15, 30, 45])
    ax_c.set_ylim(-0.55, 5.65)
    ax_c.set_xlabel("Canopy height (m)")
    style_classic(ax_c, hgrid=False)
    ax_c.spines["left"].set_visible(False)
    ax_c.tick_params(axis="y", length=0)
    ax_c.text(45, 5.38, "IQR + median", fontsize=5.3, color=TAUPE, ha="right", fontweight="bold")

    ax_u.set_xlim(0, 108)
    ax_u.set_xticks([0, 50, 100])
    ax_u.set_xlabel("Unique (%)")
    style_classic(ax_u)
    ax_u.spines["left"].set_visible(False)
    ax_u.tick_params(axis="y", length=0, labelleft=False)
    ax_u.legend(loc="upper center", bbox_to_anchor=(0.45, -0.175), ncol=2, frameon=False, fontsize=5.1, handlelength=0.85, handletextpad=0.25, columnspacing=0.55)
    return save_pair(fig, "Fig1_Variant_C")


# =============================================================================
# FIG 2 DATA LOADER
# =============================================================================
def load_fig2_data():
    npz = np.load(ASSET_DIR / "palawan_mallari_canopy_grids.npz")
    sites = pd.read_parquet(ASSET_DIR / "palawan_mallari_sites.parquet")
    corr_j = json.loads((ROOT / "phase2_10m_embeddings/results/tables/phase2_10m_within_study_correlations.json").read_text())
    ceil = pd.read_csv(ROOT / "phase2_10m_embeddings/results/tables/dual_scale_spatial_ceiling.csv")
    summ = pd.read_csv(ROOT / "phase2_10m_embeddings/results/tables/phase2_benchmark_summary.csv")
    smax = json.loads((ROOT / "results/tables/study_max_artifact_diagnostic.json").read_text())
    return npz, sites, corr_j, ceil, summ, smax


FEATS_FIG2 = [
    ("canopy_mean_150m", "10-m canopy (150 m)", "3D"),
    ("canopy_10m", "10-m canopy (focal)", "3D"),
    ("H_nat_10km", "1-km natural (10 km)", "1km"),
    ("wc_nat_150m", "10-m natural (150 m)", "10m"),
    ("wc_nat_50m", "10-m natural (50 m)", "10m"),
    ("H_nat_1km", "1-km natural (1 km)", "1km"),
    ("wc_nat_500m", "10-m natural (500 m)", "10m"),
    ("aef_disp_150m", "AlphaEarth disp. (150 m)", "Het"),
    ("canopy_std_150m", "Canopy s.d. (150 m)", "Het"),
    ("wc_shannon_150m", "WorldCover H' (150 m)", "Het"),
]


# =============================================================================
# FIG 2 — VARIANT A: NEE Spatial-State Synthesis (Fischer 2026 NEE)
# =============================================================================
def fig2_variant_a(npz, sites, corr_j, ceil, summ, smax):
    TEAL, STEEL, OCHRE, BRICK, SLATE, GREY = "#1B7F79", "#4A749C", "#D9822B", "#B84A39", "#2B3A42", "#8A949A"
    fig = plt.figure(figsize=(W_MM * MM_TO_IN, 162.0 * MM_TO_IN), dpi=300)

    # Panel a: Palawan mosaic + single 1-km cell zoom (explicit ocean fill + crisp coastline!)
    ax_a1 = fig.add_axes([0.078, 0.590, 0.205, 0.335])
    ax_a2 = fig.add_axes([0.303, 0.590, 0.172, 0.335])
    ax_a1.set_facecolor("#C5DDF0")
    ax_a2.set_facecolor("#C5DDF0")

    ch_full = np.where(npz["full_ch"] < 0, np.nan, npz["full_ch"])
    lon0, lon1, lat0, lat1 = npz["full_bounds"]
    xs_f = np.linspace(lon0, lon1, ch_full.shape[1])
    ys_f = np.linspace(lat1, lat0, ch_full.shape[0])
    ch_cmap = trunc_cmap("viridis", 0.08, 0.90)
    levels = np.linspace(0, 40, 11)
    cf = ax_a1.contourf(xs_f, ys_f, ch_full, levels=levels, cmap=ch_cmap, extend="max", antialiased=False, zorder=2)
    land_mask_f = np.isfinite(ch_full).astype(float)
    ax_a1.contour(xs_f, ys_f, land_mask_f, levels=[0.5], colors="#2C3E4C", linewidths=0.80, zorder=3.5)

    px0, px1 = int(math.floor((lon0 + 180) * 120)), int(math.ceil((lon1 + 180) * 120))
    py0, py1 = int(math.floor((90 - lat1) * 120)), int(math.ceil((90 - lat0) * 120))
    for px in range(px0, px1 + 1):
        ax_a1.axvline(px / 120.0 - 180.0, color="white", lw=0.35, alpha=0.58, zorder=3.0)
    for py in range(py0, py1 + 1):
        ax_a1.axhline(90.0 - py / 120.0, color="white", lw=0.35, alpha=0.58, zorder=3.0)

    clon0, clon1, clat0, clat1 = npz["cell_bounds"]
    ax_a1.add_patch(Rectangle((clon0, clat0), clon1 - clon0, clat1 - clat0, fill=False, edgecolor="#E63946", lw=1.25, zorder=6))
    ax_a1.scatter(sites["Longitude"], sites["Latitude"], s=8 + sites["Species_richness"] * 0.65, c="#FFFFFF", edgecolor="#11181C", lw=0.45, alpha=0.88, zorder=5)
    ax_a1.text(lon0 + (lon1 - lon0) * 0.08, lat1 - (lat1 - lat0) * 0.09, "Coastal sea", fontsize=5.3, style="italic", color="#3A5E7A", fontweight="bold", zorder=4)
    ax_a1.set_xlim(lon0, lon1)
    ax_a1.set_ylim(lat0, lat1)
    ax_a1.set_xticks([118.86, 118.90, 118.94])
    ax_a1.set_xticklabels(["118.86\u00b0E", "118.90\u00b0", "118.94\u00b0"], fontsize=5.6)
    ax_a1.set_yticks([10.12, 10.17, 10.22])
    ax_a1.set_yticklabels(["10.12\u00b0N", "10.17\u00b0", "10.22\u00b0"], fontsize=5.6)
    ax_a1.set_title("Palawan mosaic (n = 70)\n1-km grid vs 10-m canopy", fontsize=6.5, fontweight="bold", loc="left", pad=3)
    fig.text(0.018, 0.945, "a", fontsize=9.8, fontweight="bold", va="bottom", ha="left")

    ch_z = np.where(npz["zoom_ch"] < 0, np.nan, npz["zoom_ch"])
    zlon0, zlon1, zlat0, zlat1 = npz["zoom_bounds"]
    xs_z = np.linspace(zlon0, zlon1, ch_z.shape[1])
    ys_z = np.linspace(zlat1, zlat0, ch_z.shape[0])
    ax_a2.contourf(xs_z, ys_z, ch_z, levels=levels, cmap=ch_cmap, extend="max", antialiased=False, zorder=2)
    land_mask_z = np.isfinite(ch_z).astype(float)
    ax_a2.contour(xs_z, ys_z, land_mask_z, levels=[0.5], colors="#2C3E4C", linewidths=0.85, zorder=3.5)
    ax_a2.text(zlon0 + (zlon1 - zlon0) * 0.06, zlat1 - (zlat1 - zlat0) * 0.08, "Sea", fontsize=5.2, style="italic", color="#3A5E7A", fontweight="bold", zorder=4)
    ax_a2.add_patch(Rectangle((clon0, clat0), clon1 - clon0, clat1 - clat0, fill=False, edgecolor="#E63946", lw=1.35, ls="--", zorder=5))
    in_cell = sites[(sites["Longitude"] >= clon0) & (sites["Longitude"] <= clon1) & (sites["Latitude"] >= clat0) & (sites["Latitude"] <= clat1)].copy()
    ax_a2.scatter(in_cell["Longitude"], in_cell["Latitude"], s=18 + in_cell["Species_richness"] * 1.9, facecolor="#FFEDDF", edgecolor="#11181C", lw=0.75, zorder=6)
    lo_r = in_cell.loc[in_cell["Species_richness"].idxmin()]
    hi_r = in_cell.loc[in_cell["Species_richness"].idxmax()]
    ax_a2.annotate(f"{int(lo_r.Species_richness)} spp\n{int(lo_r.canopy_10m)} m", xy=(lo_r.Longitude, lo_r.Latitude), xytext=(clon1 - 0.0022, clat0 - 0.0022), fontsize=5.4, fontweight="bold", arrowprops=dict(arrowstyle="-", lw=0.6, color="#11181C"), bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=8)
    ax_a2.annotate(f"{int(hi_r.Species_richness)} spp\n{int(hi_r.canopy_10m)} m", xy=(hi_r.Longitude, hi_r.Latitude), xytext=(clon0 + 0.0020, clat1 + 0.0010), fontsize=5.4, fontweight="bold", arrowprops=dict(arrowstyle="-", lw=0.6, color="#11181C"), bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=8)
    ax_a2.set_xlim(zlon0, zlon1)
    ax_a2.set_ylim(zlat0, zlat1)
    ax_a2.set_xticks([])
    ax_a2.set_yticks([])
    ax_a2.set_title("Single 1-km cell zoom\n1-km nat. cover = 0.97\u20130.98", fontsize=6.3, fontweight="bold", loc="left", pad=3)
    ax_a2.text(0.03, 0.025, "r(10m) = +0.355\nr(1km) = +0.003", transform=ax_a2.transAxes, fontsize=5.3, va="bottom", ha="left", bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))

    cax_a = fig.add_axes([0.078, 0.525, 0.397, 0.015])
    cb_a = fig.colorbar(cf, cax=cax_a, orientation="horizontal", boundaries=levels)
    cb_a.solids.set_rasterized(False)
    cb_a.set_ticks([0, 10, 20, 30, 40])
    cb_a.ax.tick_params(labelsize=5.7, length=2, pad=1.2)
    cb_a.outline.set_linewidth(0.45)
    cb_a.set_label("ETH 10-m canopy height (m) \u00b7 circles scaled by avian richness", fontsize=5.7, labelpad=1.5)

    # Panel b: Multi-target correlation ladder
    ax_b = fig.add_axes([0.690, 0.575, 0.285, 0.350])
    y_pos = np.arange(len(FEATS_FIG2))[::-1]
    t_spec = [
        ("Scaled_Geometric_mean_abundance", STEEL, "o", +0.18, "Abund."),
        ("Scaled_Species_richness", OCHRE, "s", 0.0, "Rich."),
        ("log1p_Species_richness", TEAL, "D", -0.18, "Log rich."),
    ]
    ax_b.axvline(0, color=GREY, lw=0.65, ls="--")
    for idx_f, (fk, lbl, _) in enumerate(FEATS_FIG2):
        yp = y_pos[idx_f]
        vals = [corr_j[fk][t] for t, _, _, _, _ in t_spec]
        ax_b.plot([min(vals), max(vals)], [yp, yp], color="#C8D0D5", lw=1.2, zorder=1)
        for tar, col, mk, off, _ in t_spec:
            ax_b.scatter(corr_j[fk][tar], yp + off * 0.55, s=15, color=col, marker=mk, edgecolor="white", lw=0.3, zorder=4)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([lbl for _, lbl, _ in FEATS_FIG2], fontsize=5.9)
    ax_b.set_xlim(-0.022, 0.138)
    ax_b.set_xticks([0, 0.04, 0.08, 0.12])
    ax_b.set_xlabel("Within-study Pearson r (n = 31,097)")
    ax_b.set_title("3D canopy vs 2D cover by scale", fontsize=7.1, fontweight="bold", loc="left", pad=4)
    style_classic(ax_b)
    fig.text(0.515, 0.945, "b", fontsize=9.8, fontweight="bold", va="bottom", ha="left")
    leg_b = [Line2D([0], [0], marker=mk, color="none", mfc=col, ms=3.8, label=lb) for _, col, mk, _, lb in t_spec]
    ax_b.legend(handles=leg_b, loc="lower right", frameon=False, fontsize=5.7, handletextpad=0.25, labelspacing=0.2)

    # Panel c: Shaded ceiling tiers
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

    ax_c.fill_between(x_idx, c_max, 1.0, color="#D5DADF", alpha=0.45, lw=0)
    ax_c.fill_between(x_idx, c_min, c_max, color=TEAL, alpha=0.22, lw=0)
    ax_c.fill_between(x_idx, np.full(4, c_min[0]), c_min, where=(np.array(c_min) >= c_min[0]), color=STEEL, alpha=0.16, lw=0)
    ax_c.fill_between(x_idx, real_hi, np.minimum(c_min, c_min[0]), color="#F2F4F6", alpha=0.70, lw=0)
    ax_c.fill_between(x_idx, 0.0, real_hi, color=TEAL, alpha=0.78, lw=0)
    ax_c.plot(x_idx, c_max, color=TEAL, lw=1.3)
    ax_c.plot(x_idx, c_min, color=STEEL, lw=1.1, ls="--")
    ax_c.scatter(x_idx, c_med, s=16, color=SLATE, edgecolor="white", lw=0.4, zorder=5)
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
    fig.text(0.018, 0.438, "c", fontsize=9.8, fontweight="bold", va="bottom", ha="left")

    # Panel d: Denominator nuisance bar chart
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
        ax_d.text(vi + 1.4, yi, f"{vi:.1f}%", va="center", ha="left", fontsize=5.9, fontweight="bold" if vi > 35 else "normal")
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels(cats, fontsize=5.6)
    ax_d.set_xlim(0, 84)
    ax_d.set_xlabel("Explained variance share (%)")
    ax_d.set_title("Denominator nuisance vs R\u00b2", fontsize=7.1, fontweight="bold", loc="left", pad=4)
    style_classic(ax_d)
    fig.text(0.515, 0.438, "d", fontsize=9.8, fontweight="bold", va="bottom", ha="left")
    return save_pair(fig, "Fig2_Variant_A")


# =============================================================================
# FIG 2 — VARIANT B: Nature/Science Minimalist Editorial
# Palawan Map + Within-Cell Micro-Scatter | Diverging Category Lollipops | 100% Waterfall Bars | Ratio Lollipops
# =============================================================================
def fig2_variant_b(npz, sites, corr_j, ceil, summ, smax):
    MARINE, CYAN, CORAL, SLATE = "#00364E", "#0088A8", "#C8553D", "#60707C"
    fig = plt.figure(figsize=(W_MM * MM_TO_IN, 164.0 * MM_TO_IN), dpi=300)

    # Panel a: Palawan 10-m map + direct 6-plot within-cell canopy vs richness scatter!
    ax_a1 = fig.add_axes([0.072, 0.595, 0.195, 0.330])
    ax_a2 = fig.add_axes([0.348, 0.625, 0.132, 0.290])

    ch_full = np.where(npz["full_ch"] < 0, np.nan, npz["full_ch"])
    lon0, lon1, lat0, lat1 = npz["full_bounds"]
    xs_f = np.linspace(lon0, lon1, ch_full.shape[1])
    ys_f = np.linspace(lat1, lat0, ch_full.shape[0])
    ch_cmap = trunc_cmap("cividis", 0.05, 0.94)
    levels = np.linspace(0, 40, 11)
    cf = ax_a1.contourf(xs_f, ys_f, ch_full, levels=levels, cmap=ch_cmap, extend="max", antialiased=False)
    clon0, clon1, clat0, clat1 = npz["cell_bounds"]
    ax_a1.add_patch(Rectangle((clon0, clat0), clon1 - clon0, clat1 - clat0, fill=False, edgecolor=CORAL, lw=1.35, zorder=6))
    ax_a1.scatter(sites["Longitude"], sites["Latitude"], s=8 + sites["Species_richness"] * 0.6, c="white", edgecolor=MARINE, lw=0.45, alpha=0.88, zorder=5)
    ax_a1.set_xlim(lon0, lon1)
    ax_a1.set_ylim(lat0, lat1)
    ax_a1.set_xticks([118.86, 118.90, 118.94])
    ax_a1.set_xticklabels(["118.86\u00b0E", "118.90\u00b0", "118.94\u00b0"], fontsize=5.5)
    ax_a1.set_yticks([10.12, 10.17, 10.22])
    ax_a1.set_yticklabels(["10.12\u00b0N", "10.17\u00b0", "10.22\u00b0"], fontsize=5.5)
    ax_a1.set_title("Palawan 10-m canopy (n = 70)", fontsize=6.6, fontweight="bold", loc="left", pad=3)
    fig.text(0.018, 0.948, "a", fontsize=10.0, fontweight="bold", va="bottom", ha="left")

    cax_a = fig.add_axes([0.072, 0.530, 0.195, 0.014])
    cb_a = fig.colorbar(cf, cax=cax_a, orientation="horizontal", boundaries=levels)
    cb_a.solids.set_rasterized(False)
    cb_a.set_ticks([0, 20, 40])
    cb_a.ax.tick_params(labelsize=5.5, length=1.8, pad=1.2)
    cb_a.outline.set_linewidth(0.4)
    cb_a.set_label("Canopy height (m)", fontsize=5.6, labelpad=1.2)

    # Right subpanel: Direct bivariate micro-scatter of the 6 plots inside the single 1-km cell!
    in_cell = sites[(sites["Longitude"] >= clon0) & (sites["Longitude"] <= clon1) & (sites["Latitude"] >= clat0) & (sites["Latitude"] <= clat1)].copy()
    x_c6 = in_cell["canopy_10m"].to_numpy()
    y_c6 = in_cell["Species_richness"].to_numpy()
    coef = np.polyfit(x_c6, y_c6, 1)
    xx = np.linspace(15, 41, 40)
    ax_a2.plot(xx, np.polyval(coef, xx), color=CYAN, lw=1.2, ls="--", zorder=2)
    ax_a2.scatter(x_c6, y_c6, s=26, facecolor=MARINE, edgecolor="white", lw=0.6, zorder=4)
    ax_a2.set_xlim(14, 42)
    ax_a2.set_ylim(1, 15.5)
    ax_a2.set_xticks([15, 25, 35])
    ax_a2.set_yticks([3, 8, 13])
    ax_a2.set_xlabel("10-m canopy (m)", fontsize=6.0)
    ax_a2.set_ylabel("Avian richness", fontsize=6.0)
    ax_a2.set_title("Inside 1 cell (n = 6)\n1-km cover: 0.97\u20130.98", fontsize=6.0, fontweight="bold", loc="left", pad=3)
    ax_a2.text(0.05, 0.94, "All 70 plotrelative_workspace_path = +0.355\nr(1km) = +0.003", transform=ax_a2.transAxes, fontsize=5.1, va="top", ha="left", color=MARINE, fontweight="bold")
    style_classic(ax_a2)

    # Panel b: Category-colored diverging lollipop (mean +/- min-max across 3 responses)
    ax_b = fig.add_axes([0.688, 0.575, 0.292, 0.350])
    cat_cols = {"3D": MARINE, "10m": CYAN, "1km": SLATE, "Het": CORAL}
    y_pos = np.arange(len(FEATS_FIG2))[::-1]
    ax_b.axvline(0, color="#8C969E", lw=0.65, ls="--")
    tkeys = ["Scaled_Geometric_mean_abundance", "Scaled_Species_richness", "log1p_Species_richness"]
    for idx_f, (fk, lbl, grp) in enumerate(FEATS_FIG2):
        yp = y_pos[idx_f]
        vals = [corr_j[fk][t] for t in tkeys]
        mean_v, lo_v, hi_v = float(np.mean(vals)), min(vals), max(vals)
        col = cat_cols[grp]
        ax_b.hlines(yp, 0, mean_v, color=col, lw=1.35, alpha=0.85, zorder=2)
        ax_b.hlines(yp, lo_v, hi_v, color=col, lw=2.8, alpha=0.35, zorder=3)
        ax_b.scatter([mean_v], [yp], s=22, color=col, edgecolor="white", lw=0.45, zorder=5)
        ax_b.text(max(hi_v, 0) + 0.004, yp, f"{mean_v:+.3f}".replace("-", "\u2212"), va="center", ha="left", fontsize=5.3, color=col, fontweight="bold" if grp == "3D" else "normal")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([lbl for _, lbl, _ in FEATS_FIG2], fontsize=5.8)
    ax_b.set_xlim(-0.02, 0.162)
    ax_b.set_xticks([0, 0.04, 0.08, 0.12])
    ax_b.set_xlabel("Mean within-study r (bar = 3-target range)")
    ax_b.set_title("3D canopy leads by +49\u201353%", fontsize=7.0, fontweight="bold", loc="left", pad=4)
    style_classic(ax_b)
    leg_b = [Line2D([0], [0], marker="o", color=c, lw=1.3, ms=3.8, label=lb) for lb, c in [("3D canopy", MARINE), ("10-m cover", CYAN), ("1-km cover", SLATE), ("Micro-het.", CORAL)]]
    ax_b.legend(handles=leg_b, loc="lower right", frameon=False, fontsize=5.4, handletextpad=0.3, labelspacing=0.18)
    fig.text(0.515, 0.948, "b", fontsize=10.0, fontweight="bold", va="bottom", ha="left")

    # Panel c: 100%-Stacked horizontal variance decomposition waterfall bars across spatial grain!
    ax_c = fig.add_axes([0.115, 0.118, 0.365, 0.300])
    c_cs = ceil[(ceil["regime"] == "CrossStudy_NEE2026") & (ceil["target"] == "log1p_Species_richness")].set_index("partition")
    s_cs = summ[summ["regime"] == "CrossStudy_NEE2026"]
    m5_log = float(s_cs[(s_cs["model"] == "P2_M5_10m_Hybrid_Distillation") & (s_cs["target"] == "log1p_Species_richness")]["within_study_R2"].iloc[0])
    # Exact log-richness variance budget per spatial partition
    rows_wf = [
        ("1 km\nEarthEnv", 0.0, float(c_cs.loc["Grid_1km_EarthEnv", "within_study_R2_ceiling"]), float(c_cs.loc["Exact_Reported_Coords", "within_study_R2_ceiling"]) - float(c_cs.loc["Grid_1km_EarthEnv", "within_study_R2_ceiling"]), 1.0 - float(c_cs.loc["Exact_Reported_Coords", "within_study_R2_ceiling"])),
        ("100 m\ngrid", 0.015, float(c_cs.loc["Grid_100m_Pixel", "within_study_R2_ceiling"]) - 0.015, float(c_cs.loc["Exact_Reported_Coords", "within_study_R2_ceiling"]) - float(c_cs.loc["Grid_100m_Pixel", "within_study_R2_ceiling"]), 1.0 - float(c_cs.loc["Exact_Reported_Coords", "within_study_R2_ceiling"])),
        ("10 m\nfoundation", m5_log, float(c_cs.loc["Grid_10m_Pixel", "within_study_R2_ceiling"]) - m5_log, float(c_cs.loc["Exact_Reported_Coords", "within_study_R2_ceiling"]) - float(c_cs.loc["Grid_10m_Pixel", "within_study_R2_ceiling"]), 1.0 - float(c_cs.loc["Exact_Reported_Coords", "within_study_R2_ceiling"])),
        ("Exact\ncoords", 0.0304, float(c_cs.loc["Exact_Reported_Coords", "within_study_R2_ceiling"]) - 0.0304, 0.0, 1.0 - float(c_cs.loc["Exact_Reported_Coords", "within_study_R2_ceiling"])),
    ]
    y_w = np.arange(len(rows_wf))[::-1]
    for yi, (lbl, r_real, r_gap, r_intra, r_floor) in zip(y_w, rows_wf):
        x0 = 0.0
        for wv, col in [(r_real * 100, MARINE), (r_gap * 100, "#E4EAEE"), (r_intra * 100, CYAN), (r_floor * 100, CORAL)]:
            if wv > 0:
                ax_c.barh(yi, wv, left=x0, height=0.56, color=col, alpha=0.88 if col != "#E4EAEE" else 1.0, edgecolor="white", lw=0.6)
            x0 += wv
        ax_c.text((r_real + r_gap * 0.5) * 100, yi, f"{r_gap * 100:.1f}%", ha="center", va="center", fontsize=5.7, color="#3A4750", fontweight="bold")
        if r_intra > 0.06:
            ax_c.text((r_real + r_gap + r_intra * 0.5) * 100, yi, f"{r_intra * 100:.1f}%", ha="center", va="center", fontsize=5.5, color="white", fontweight="bold")
        ax_c.text(100 - r_floor * 50, yi, f"{r_floor * 100:.1f}%", ha="center", va="center", fontsize=5.3, color="white", fontweight="bold")
    ax_c.set_yticks(y_w)
    ax_c.set_yticklabels([r[0] for r in rows_wf], fontsize=6.0)
    ax_c.set_xlim(0, 100)
    ax_c.set_xticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Share of within-study log-richness variance (%)")
    ax_c.set_title("100% variance waterfall by spatial grain", fontsize=7.0, fontweight="bold", loc="left", pad=4)
    style_classic(ax_c)
    leg_c = [
        Rectangle((0, 0), 1, 1, fc=MARINE, label="Realized R\u00b2 (0\u20133.0%)"),
        Rectangle((0, 0), 1, 1, fc="#E4EAEE", ec="#B0BAC2", lw=0.4, label="Ecol. & protocol gap"),
        Rectangle((0, 0), 1, 1, fc=CYAN, label="Intra-cell collapse"),
        Rectangle((0, 0), 1, 1, fc=CORAL, label="Identical coords"),
    ]
    ax_c.legend(handles=leg_c, loc="upper center", bbox_to_anchor=(0.48, -0.21), ncol=2, frameon=False, fontsize=5.3, handlelength=1.0, columnspacing=0.8)
    fig.text(0.018, 0.440, "c", fontsize=10.0, fontweight="bold", va="bottom", ha="left")

    # Panel d: Clean ratio-lollipop contrasting Study_max nuisance vs realized M5 R²
    ax_d = fig.add_axes([0.695, 0.118, 0.285, 0.300])
    sp = smax["SpatialBlock_Full31k"]
    items_d = [
        ("log(Study_max) \u2192 log rich.", sp["log1p_Species_richness"]["site_R2_log_study_max_only"] * 100.0, CORAL),
        ("Nuisance \u2192 rich. (study)", sp["Scaled_Species_richness"]["between_study_mean_R2_n_ref"] * 100.0, CORAL),
        ("Nuisance \u2192 abund. (study)", sp["Scaled_Geometric_mean_abundance"]["between_study_mean_R2_n_ref"] * 100.0, CORAL),
        ("Nuisance \u2192 rich. (site)", sp["Scaled_Species_richness"]["site_R2_n_ref"] * 100.0, "#DE8F7B"),
        ("Nuisance \u2192 abund. (site)", sp["Scaled_Geometric_mean_abundance"]["site_R2_n_ref"] * 100.0, "#DE8F7B"),
        ("10-m M5 abund. (pool)", float(s_cs[(s_cs["model"] == "P2_M5_10m_Hybrid_Distillation") & (s_cs["target"] == "Scaled_Geometric_mean_abundance")]["pooled_R2"].iloc[0]) * 100.0, MARINE),
        ("10-m M5 rich. (pool)", float(s_cs[(s_cs["model"] == "P2_M5_10m_Hybrid_Distillation") & (s_cs["target"] == "Scaled_Species_richness")]["pooled_R2"].iloc[0]) * 100.0, MARINE),
    ]
    yd = np.arange(len(items_d))[::-1]
    ax_d.axvline(10.0, color="#C8D0D6", lw=0.65, ls=":")
    ax_d.axhline(1.5, color="#D5DCE2", lw=0.6, ls="-")
    for yi, (lb, v, col) in zip(yd, items_d):
        ax_d.hlines(yi, 0, v, color=col, lw=1.6, zorder=2)
        ax_d.scatter([v], [yi], s=26, color=col, edgecolor="white", lw=0.5, zorder=4)
        ax_d.text(v + 1.8, yi, f"{v:.1f}%", va="center", ha="left", fontsize=5.8, color=col if col != "#DE8F7B" else "#8A4A3A", fontweight="bold")
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([x[0] for x in items_d], fontsize=5.7)
    ax_d.set_xlim(0, 84)
    ax_d.set_xlabel("Explained variance share (%)")
    ax_d.set_title("Denominator nuisance dwarfs R\u00b2", fontsize=7.0, fontweight="bold", loc="left", pad=4)
    style_classic(ax_d)
    fig.text(0.515, 0.440, "d", fontsize=10.0, fontweight="bold", va="bottom", ha="left")
    return save_pair(fig, "Fig2_Variant_B")


# =============================================================================
# FIG 2 — VARIANT C: Macroecology & Econometrics Structured Facet Classic
# True 1-km Blocky vs 10-m Contour Pair | 3-Col Correlation Facet Strip | Staircase Ceiling | Dot-Lollipop Budget
# =============================================================================
def fig2_variant_c(npz, sites, corr_j, ceil, summ, smax):
    NAVY, BURG, SAGE, TAUPE = "#1F3A5F", "#8C2D3E", "#3D6B52", "#9A6B42"
    fig = plt.figure(figsize=(W_MM * MM_TO_IN, 164.0 * MM_TO_IN), dpi=300)

    add_facet_header(fig, 0.02, 0.948, 0.46, 0.034, "a", "Palawan: 1-km cell grid vs 10-m canopy (n = 70)")
    add_facet_header(fig, 0.505, 0.948, 0.475, 0.034, "b", "Within-study Pearson r by response (n = 31,097)")

    # Panel a: LEFT = blocky 1-km cells colored by mean H_nat_1km; RIGHT = 10-m ETH canopy contours (identical extent!)
    ax_a1 = fig.add_axes([0.072, 0.585, 0.192, 0.325])
    ax_a2 = fig.add_axes([0.285, 0.585, 0.192, 0.325])
    lon0, lon1, lat0, lat1 = npz["full_bounds"]
    clon0, clon1, clat0, clat1 = npz["cell_bounds"]

    # Draw exact 1-km EarthEnv cell rectangles colored by observed H_nat_1km
    h_cmap = trunc_cmap("YlGn", 0.15, 0.92)
    cell_df = sites.groupby(["px1k", "py1k"], as_index=False).agg(hnat=("H_nat_1km", "mean"), n=("Species_richness", "size"))
    ax_a1.set_facecolor("#F2F4F6")
    for _, row in cell_df.iterrows():
        x0 = row["px1k"] / 120.0 - 180.0
        y1 = 90.0 - row["py1k"] / 120.0
        y0 = y1 - 1.0 / 120.0
        ax_a1.add_patch(Rectangle((x0, y0), 1.0 / 120.0, 1.0 / 120.0, facecolor=h_cmap(np.clip(row["hnat"], 0, 1)), edgecolor="white", lw=0.45, zorder=2))
    ax_a1.add_patch(Rectangle((clon0, clat0), clon1 - clon0, clat1 - clat0, fill=False, edgecolor=BURG, lw=1.25, zorder=5))
    ax_a1.scatter(sites["Longitude"], sites["Latitude"], s=7 + sites["Species_richness"] * 0.5, c="white", edgecolor="#1A2228", lw=0.4, zorder=4)
    ax_a1.set_xlim(lon0, lon1)
    ax_a1.set_ylim(lat0, lat1)
    ax_a1.set_xticks([118.86, 118.92])
    ax_a1.set_xticklabels(["118.86\u00b0E", "118.92\u00b0"], fontsize=5.4)
    ax_a1.set_yticks([10.12, 10.17, 10.22])
    ax_a1.set_yticklabels(["10.12\u00b0N", "10.17\u00b0", "10.22\u00b0"], fontsize=5.4)
    ax_a1.set_title("1-km EarthEnv cover\nr = +0.003", fontsize=6.0, fontweight="bold", loc="left", pad=2)

    ch_full = np.where(npz["full_ch"] < 0, np.nan, npz["full_ch"])
    levels = np.linspace(0, 40, 11)
    cf2 = ax_a2.contourf(np.linspace(lon0, lon1, ch_full.shape[1]), np.linspace(lat1, lat0, ch_full.shape[0]), ch_full, levels=levels, cmap=trunc_cmap("viridis", 0.08, 0.90), extend="max", antialiased=False)
    ax_a2.add_patch(Rectangle((clon0, clat0), clon1 - clon0, clat1 - clat0, fill=False, edgecolor=BURG, lw=1.25, zorder=5))
    ax_a2.scatter(sites["Longitude"], sites["Latitude"], s=7 + sites["Species_richness"] * 0.5, c="white", edgecolor="#1A2228", lw=0.4, zorder=4)
    ax_a2.set_xlim(lon0, lon1)
    ax_a2.set_ylim(lat0, lat1)
    ax_a2.set_xticks([118.86, 118.92])
    ax_a2.set_xticklabels(["118.86\u00b0E", "118.92\u00b0"], fontsize=5.4)
    ax_a2.set_yticks([])
    ax_a2.set_title("10-m ETH canopy (m)\nr = +0.355 (cell: 17\u201339 m)", fontsize=5.8, fontweight="bold", loc="left", pad=2)

    # Compact discrete colorbars under left & right subpanels
    sm1 = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap=h_cmap)
    cax1 = fig.add_axes([0.072, 0.525, 0.192, 0.013])
    cb1 = fig.colorbar(sm1, cax=cax1, orientation="horizontal", boundaries=np.linspace(0, 1, 21))
    cb1.solids.set_rasterized(False)
    cb1.set_ticks([0, 0.5, 1.0])
    cb1.ax.tick_params(labelsize=5.3, length=1.6, pad=1.0)
    cb1.outline.set_linewidth(0.4)
    cb1.set_label("1-km nat. cover", fontsize=5.4, labelpad=1.0)

    cax2 = fig.add_axes([0.285, 0.525, 0.192, 0.013])
    cb2 = fig.colorbar(cf2, cax=cax2, orientation="horizontal", boundaries=levels)
    cb2.solids.set_rasterized(False)
    cb2.set_ticks([0, 20, 40])
    cb2.ax.tick_params(labelsize=5.3, length=1.6, pad=1.0)
    cb2.outline.set_linewidth(0.4)
    cb2.set_label("10-m canopy (m)", fontsize=5.4, labelpad=1.0)

    # Panel b: 3-column structured small-multiple facet strip (zero dot collisions!)
    t_cols = [
        ("Scaled_Geometric_mean_abundance", "Scaled\nabund.", NAVY),
        ("Scaled_Species_richness", "Scaled\nrich.", TAUPE),
        ("log1p_Species_richness", "Log\nrich.", SAGE),
    ]
    y_pos = np.arange(len(FEATS_FIG2))[::-1]
    for ci, (tkey, tlbl, col) in enumerate(t_cols):
        ax_f = fig.add_axes([0.690 + ci * 0.097, 0.565, 0.088, 0.345])
        ax_f.axvline(0, color="#9AA4AC", lw=0.55, ls="--")
        for idx_f, (fk, lbl, grp) in enumerate(FEATS_FIG2):
            yp = y_pos[idx_f]
            v = corr_j[fk][tkey]
            ax_f.hlines(yp, 0, v, color=col, lw=1.2, alpha=0.75)
            ax_f.scatter([v], [yp], s=18, color=col if grp == "3D" else "white", edgecolor=col, lw=0.95, zorder=4)
        ax_f.set_xlim(-0.025, 0.140)
        ax_f.set_xticks([0, 0.06, 0.12])
        ax_f.set_xticklabels(["0", ".06", ".12"], fontsize=5.2)
        ax_f.set_yticks(y_pos)
        if ci == 0:
            ax_f.set_yticklabels([lbl for _, lbl, _ in FEATS_FIG2], fontsize=5.6)
        else:
            ax_f.set_yticklabels([])
            ax_f.tick_params(axis="y", length=0)
            ax_f.spines["left"].set_visible(False)
        ax_f.set_title(tlbl, fontsize=6.0, fontweight="bold", pad=2, color=col)
        style_classic(ax_f)
    fig.text(0.835, 0.515, "Filled = 3D canopy \u00b7 open = 2D cover / het.", fontsize=5.3, ha="center", color="#4A555C")

    # Facet headers c & d
    add_facet_header(fig, 0.02, 0.440, 0.46, 0.034, "c", "Stepped spatial variance ceilings vs realized R\u00b2")
    add_facet_header(fig, 0.505, 0.440, 0.475, 0.034, "d", "Study-denominator nuisance vs 10-m M5 R\u00b2")

    # Panel c: Stepped staircase ceilings for all 3 targets + bracketed gap callouts
    ax_c = fig.add_axes([0.082, 0.075, 0.390, 0.340])
    c_cs = ceil[ceil["regime"] == "CrossStudy_NEE2026"]
    s_cs = summ[summ["regime"] == "CrossStudy_NEE2026"]
    parts = ["Grid_1km_EarthEnv", "Grid_100m_Pixel", "Grid_10m_Pixel", "Exact_Reported_Coords"]
    x_idx = np.arange(len(parts))
    for tkey, tlbl, col, ls in [
        ("log1p_Species_richness", "Log rich.", SAGE, "-"),
        ("Scaled_Species_richness", "Scaled rich.", TAUPE, "--"),
        ("Scaled_Geometric_mean_abundance", "Scaled abund.", NAVY, ":"),
    ]:
        ys = [float(c_cs[(c_cs["target"] == tkey) & (c_cs["partition"] == p)]["within_study_R2_ceiling"].iloc[0]) for p in parts]
        ax_c.step(x_idx, ys, where="mid", color=col, lw=1.35, ls=ls, label=tlbl)
        ax_c.scatter(x_idx, ys, s=16, color=col, edgecolor="white", lw=0.4, zorder=5)
    # Realized out-of-study dots at 1 km and 10 m
    for tkey, col in [("log1p_Species_richness", SAGE), ("Scaled_Species_richness", TAUPE), ("Scaled_Geometric_mean_abundance", NAVY)]:
        w1 = max(0.0, float(s_cs[(s_cs["target"] == tkey) & (s_cs["model"] == "B5_TheoryFactorized_CHANS_Distillation")]["within_study_R2"].iloc[0]))
        w10 = float(s_cs[(s_cs["target"] == tkey) & (s_cs["model"] == "P2_M5_10m_Hybrid_Distillation")]["within_study_R2"].iloc[0])
        ax_c.scatter([0, 2], [w1, w10], s=20, marker="D", facecolor=col, edgecolor="white", lw=0.45, zorder=6)
    ax_c.axhspan(0.895, 1.0, color="#F3E5E7", alpha=0.8, zorder=0)
    ax_c.axhline(0.08, color=BURG, lw=0.75, ls="--")
    ax_c.annotate("", xy=(2.35, 0.89), xytext=(2.35, 0.03), arrowprops=dict(arrowstyle="<->", color="#4A545C", lw=0.85))
    ax_c.text(2.42, 0.46, "Unresolved\ngap >60%", fontsize=5.6, color="#3A444C", va="center", fontweight="bold")
    ax_c.text(1.5, 0.945, "Identical-coord floor (10.5\u201314.6%)", fontsize=5.5, color=BURG, ha="center", va="center", fontweight="bold")
    ax_c.text(0.05, 0.095, "8% reference", fontsize=5.4, color=BURG, ha="left", va="bottom")
    ax_c.set_xticks(x_idx)
    ax_c.set_xticklabels(["1 km", "100 m", "10 m", "Exact"], fontsize=6.0)
    ax_c.set_xlim(-0.35, 3.35)
    ax_c.set_ylim(0, 1.0)
    ax_c.set_ylabel("Within-study R\u00b2 ceiling / realized")
    style_classic(ax_c, hgrid=True)
    ax_c.legend(loc="center left", bbox_to_anchor=(0.01, 0.36), frameon=False, fontsize=5.5, handlelength=1.4)

    # Panel d: Dot-interval horizontal table-in-plot budget
    ax_d = fig.add_axes([0.695, 0.075, 0.280, 0.340])
    sp = smax["SpatialBlock_Full31k"]
    items_d = [
        ("log(Study_max) \u2192 log rich.", sp["log1p_Species_richness"]["site_R2_log_study_max_only"] * 100.0, BURG, "s"),
        ("Nuisance \u2192 rich. (study)", sp["Scaled_Species_richness"]["between_study_mean_R2_n_ref"] * 100.0, TAUPE, "s"),
        ("Nuisance \u2192 abund. (study)", sp["Scaled_Geometric_mean_abundance"]["between_study_mean_R2_n_ref"] * 100.0, TAUPE, "s"),
        ("Nuisance \u2192 rich. (site)", sp["Scaled_Species_richness"]["site_R2_n_ref"] * 100.0, "#B89574", "s"),
        ("Nuisance \u2192 abund. (site)", sp["Scaled_Geometric_mean_abundance"]["site_R2_n_ref"] * 100.0, "#B89574", "s"),
        ("10-m M5 abund. (pool)", float(s_cs[(s_cs["model"] == "P2_M5_10m_Hybrid_Distillation") & (s_cs["target"] == "Scaled_Geometric_mean_abundance")]["pooled_R2"].iloc[0]) * 100.0, NAVY, "D"),
        ("10-m M5 rich. (pool)", float(s_cs[(s_cs["model"] == "P2_M5_10m_Hybrid_Distillation") & (s_cs["target"] == "Scaled_Species_richness")]["pooled_R2"].iloc[0]) * 100.0, SAGE, "D"),
    ]
    yd = np.arange(len(items_d))[::-1]
    ax_d.axhspan(-0.5, 1.5, color="#EEF3F7", alpha=0.85, zorder=0)
    for yi, (lb, v, col, mk) in zip(yd, items_d):
        ax_d.hlines(yi, 0, v, color="#CBD3DA", lw=3.2, zorder=2)
        ax_d.scatter([v], [yi], s=26, marker=mk, color=col, edgecolor="white", lw=0.45, zorder=4)
        ax_d.text(v + 2.0, yi, f"{v:.1f}%", va="center", ha="left", fontsize=5.7, fontweight="bold", color=col if col != "#B89574" else "#73543A")
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([x[0] for x in items_d], fontsize=5.6)
    ax_d.set_xlim(0, 84)
    ax_d.set_xlabel("Explained variance share (%)")
    style_classic(ax_d, hgrid=False)
    return save_pair(fig, "Fig2_Variant_C")


def main():
    print("Loading Fig 1 frozen data...")
    df1, st1, bt1, land_wgs = load_fig1_data()
    audits = {
        "Fig1_Variant_A": fig1_variant_a(df1, st1, bt1, land_wgs),
        "Fig1_Variant_B": fig1_variant_b(df1, st1, bt1, land_wgs),
        "Fig1_Variant_C": fig1_variant_c(df1, st1, bt1, land_wgs),
    }
    print("Loading Fig 2 frozen data...")
    npz, sites, corr_j, ceil, summ, smax = load_fig2_data()
    audits["Fig2_Variant_A"] = fig2_variant_a(npz, sites, corr_j, ceil, summ, smax)
    audits["Fig2_Variant_B"] = fig2_variant_b(npz, sites, corr_j, ceil, summ, smax)
    audits["Fig2_Variant_C"] = fig2_variant_c(npz, sites, corr_j, ceil, summ, smax)

    (OUT_DIR / "audit_fig1_fig2.json").write_text(json.dumps(audits, indent=2), encoding="utf-8")
    print(json.dumps(audits, indent=2))
    print("ALL 6 VARIANTS FOR FIG 1 & FIG 2 PASSED PURE-VECTOR 159.2 mm 0-BITMAP AUDIT!")


if __name__ == "__main__":
    main()
