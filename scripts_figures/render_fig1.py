from line10_fig_style_lock import ROOT, ASSET_DIR, canvas, style_classic, finish, header, threshold_labels, TICK, LABEL, GRID_LW, DATA_LW


import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as MplPolygon
import numpy as np
import pandas as pd

from pyproj import Transformer
from scipy.stats import gaussian_kde

def trunc_cmap(name, lo=0.12, hi=0.88, n=256):
    base = plt.get_cmap(name)
    return mpl.colors.LinearSegmentedColormap.from_list(
        f"{name}_{lo}_{hi}", base(np.linspace(lo, hi, n))
    )


def make_proj_boundary(transformer, n=320):
    lats = np.linspace(-89.5, 89.5, n)
    lx, ly = transformer.transform(np.full(n, -179.95), lats)
    rx, ry = transformer.transform(np.full(n, 179.95), lats[::-1])
    return np.column_stack([np.r_[lx, rx], np.r_[ly, ry]])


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

    fig = canvas(171)

    header(fig, .021, .968, "a", "Global coverage of PREDICTS and BioTIME 2.0")
    fig.text(.051, .940, f"{len(st):,} PREDICTS studies ({len(df):,} sites) and {len(bt_st)} BioTIME studies more than 10 km from PREDICTS", fontsize=LABEL)
    header(fig, .021, .431, "b", "Microhabitat state space")
    header(fig, .537, .431, "c", "Canopy structure by biome")
    # Panel a: Equal-area Mollweide with distinct ocean/land fills & crisp coastline
    ax_a = fig.add_axes([0.025, 0.575, 0.95, 0.35])
    ell = make_proj_boundary(tr)
    ax_a.add_patch(MplPolygon(ell, closed=True, facecolor="#C5DDF0", alpha=1.0, edgecolor="#5C768C", lw=0.80, zorder=0))
    for lat_g in (-60, -30, 0, 30, 60):
        lons_g = np.linspace(-179.9, 179.9, 180)
        gx, gy = tr.transform(lons_g, np.full_like(lons_g, lat_g))
        ax_a.plot(gx, gy, color="#9AB8D1", lw=GRID_LW, ls=":" if lat_g != 0 else "--", alpha=0.85, zorder=0.6)
    for lon_g in (-120, -60, 0, 60, 120):
        lats_g = np.linspace(-88.5, 88.5, 120)
        gx, gy = tr.transform(np.full_like(lats_g, lon_g), lats_g)
        ax_a.plot(gx, gy, color="#A9C3D8", lw=GRID_LW, ls=":", alpha=0.75, zorder=0.6)
    land.plot(ax=ax_a, facecolor="#EFECE4", edgecolor="#53626E", lw=DATA_LW, zorder=1.5)

    sx, sy = tr.transform(st["lon"].to_numpy(), st["lat"].to_numpy())
    dv = np.clip(st["delta_wr2"].to_numpy(), -0.10, 0.10)
    sz = 7.5 + 2.0 * np.sqrt(np.clip(st["n_sites"].to_numpy(), 1, 400))
    div_cmap = mpl.colors.LinearSegmentedColormap.from_list("nee_div", ["#B84A39", "#E5B48A", "#F4F3EE", "#73BFB8", "#136F63"])
    norm = mpl.colors.TwoSlopeNorm(vmin=-0.10, vcenter=0.0, vmax=0.10)
    m_gps = st["high_gps"].to_numpy()
    ax_a.scatter(sx[~m_gps], sy[~m_gps], s=sz[~m_gps], facecolors="none", edgecolors=div_cmap(norm(dv[~m_gps])), lw=0.75, zorder=3)
    sc = ax_a.scatter(sx[m_gps], sy[m_gps], s=sz[m_gps], c=dv[m_gps], cmap=div_cmap, norm=norm, edgecolors="#1E262C", lw=0.25, alpha=0.88, zorder=4)
    bx, by = tr.transform(bt_st["lon"].to_numpy(), bt_st["lat"].to_numpy())
    ax_a.scatter(bx, by, s=15, marker="D", facecolor="#1F2A30", edgecolor="white", lw=GRID_LW, alpha=0.92, zorder=5)
    ax_a.set_xlim(ell[:, 0].min() * 1.01, ell[:, 0].max() * 1.01)
    ax_a.set_ylim(ell[:, 1].min() * 1.04, ell[:, 1].max() * 1.04)
    ax_a.set_aspect("equal")
    ax_a.axis("off")

    cax = fig.add_axes([0.12, 0.534, 0.30, 0.014])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", boundaries=np.linspace(-0.10, 0.10, 41))
    cb.solids.set_rasterized(False)
    cb.set_ticks([-0.10, 0.0, 0.10])
    cb.set_ticklabels(["\u22120.10", "0", "+0.10"])
    cb.ax.tick_params(labelsize=TICK, length=2, pad=1.4)
    cb.outline.set_linewidth(0.45)
    cb.set_label("Study \u0394within-study R\u00b2 (10-m M5 \u2212 1-km B5)", fontsize=LABEL, labelpad=1.5)

    handles = [
        Line2D([0], [0], marker="o", color="none", mfc=TEAL, mec="#1E262C", mew=0.35, ms=4.4, label="PREDICTS precise GPS (558)"),
        Line2D([0], [0], marker="o", color="none", mfc="none", mec=OCHRE, mew=0.85, ms=4.4, label="PREDICTS coarse coords (160)"),
        Line2D([0], [0], marker="D", color="none", mfc="#1F2A30", mec="white", mew=0.45, ms=4.2, label="BioTIME 2.0 >10 km (102)"),
    ]
    ax_a.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.02, -0.25), frameon=False, fontsize=LABEL, handletextpad=0.3, labelspacing=0.22)

    # Panel b: 2D hexbin state space
    ax_b = fig.add_axes([0.081, 0.157, 0.38, 0.245])
    sub = df[["wc_nat_500m", "canopy_mean_150m", "log_sr"]].dropna()
    hb = ax_b.hexbin(
        sub["wc_nat_500m"] * 100.0, sub["canopy_mean_150m"], C=sub["log_sr"],
        reduce_C_function=np.median, gridsize=22, mincnt=8,
        cmap=trunc_cmap("viridis", 0.10, 0.90), vmin=1.2, vmax=3.8, lw=0.15, edgecolors="white",
    )
    ax_b.axvline(25.0, color=BRICK, lw=1.0, ls="--", zorder=5)
    ax_b.text(27.0, 39.5, "\n".join(threshold_labels()), color=BRICK, fontsize=TICK, fontweight="bold", va="top")
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, 42)
    ax_b.set_xlabel("Natural habitat within 500 m (%)")
    ax_b.set_ylabel("Canopy height at 150 m (m)")
    style_classic(ax_b)

    cax_b = fig.add_axes([0.105, 0.067, 0.332, 0.011])
    cb_b = fig.colorbar(hb, cax=cax_b, orientation="horizontal", ticks=[1.2, 2, 3, 3.8], boundaries=np.linspace(1.2, 3.8, 33))
    cb_b.solids.set_rasterized(False)
    cb_b.set_label("Median log(richness + 1)", fontsize=LABEL, labelpad=2.5)
    cb_b.ax.tick_params(labelsize=TICK, length=2, pad=1.4)
    cb_b.outline.set_linewidth(0.45)

    # Panel c: Biome ridgelines
    ax_c = fig.add_axes([0.703, 0.157, 0.277, 0.245])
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
        ax_c.plot(xs, idx + dens, color="white", lw=DATA_LW, zorder=10 - idx + 0.1)
        ax_c.hlines(idx, 0, 45, color="#CFD6DA", lw=GRID_LW, zorder=10 - idx + 0.05)
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        ax_c.plot([q25, q75], [idx + 0.08, idx + 0.08], color="#1E262C", lw=1.2, zorder=10 - idx + 0.3)
        ax_c.scatter([q50], [idx + 0.08], s=14, color="#1E262C", edgecolor="white", lw=GRID_LW, zorder=10 - idx + 0.4)
        ax_c.text(58.5, idx + 0.24, f"{med1k:.0f}\u2192{med10:.0f}%", fontsize=TICK, color=SLATE, ha="right", va="center")
    ax_c.text(58.5, 5.62, "1-km\u219210-m\nunique", fontsize=TICK, color="#526068", fontweight="bold", ha="right", va="bottom")
    ax_c.set_yticks(np.arange(len(BIOME_ORDER)))
    ax_c.set_yticklabels(["Temperate grass/shrub", "Mediterranean/xeric", "Tropical dry/savanna", "Conifer/boreal", "Temperate broadleaf", "Tropical moist forest"], fontsize=TICK)
    ax_c.set_xlim(0, 59)
    ax_c.set_xticks([0, 10, 20, 30, 40])
    ax_c.set_ylim(-0.15, 6.25)
    ax_c.set_xlabel("Focal 10-m canopy height (m)")
    style_classic(ax_c)
    ax_c.spines["left"].set_visible(False)
    ax_c.tick_params(axis="y", length=0)
    return fig

if __name__ == "__main__":
    finish(fig1_variant_a(*load_fig1_data()), "fig1")
