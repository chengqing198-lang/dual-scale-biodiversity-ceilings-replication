from line10_fig_style_lock import ROOT, ASSET_DIR, canvas, style_classic, finish, header, TICK, LABEL, TITLE, GRID_LW, DATA_LW
import json
import math


import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


def trunc_cmap(name, lo=0.12, hi=0.88, n=256):
    base = plt.get_cmap(name)
    return mpl.colors.LinearSegmentedColormap.from_list(
        f"{name}_{lo}_{hi}", base(np.linspace(lo, hi, n))
    )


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
    ("aef_disp_150m", "AE dispersion (150 m)", "Het"),
    ("canopy_std_150m", "Canopy s.d. (150 m)", "Het"),
    ("wc_shannon_150m", "WorldCover H' (150 m)", "Het"),
]


# =============================================================================
# FIG 2 — VARIANT A: NEE Spatial-State Synthesis (Fischer 2026 NEE)
# =============================================================================
def fig2_variant_a(npz, sites, corr_j, ceil, summ, smax):
    TEAL, STEEL, OCHRE, BRICK, SLATE, GREY = "#1B7F79", "#4A749C", "#D9822B", "#B84A39", "#2B3A42", "#8A949A"
    fig = canvas(183)

    header(fig, .021, .969, "a", "Palawan canopy at two scales")
    header(fig, .524, .969, "b", "Canopy and cover by scale")
    header(fig, .021, .434, "c", "Spatial predictability ceilings")
    header(fig, .524, .434, "d", "Study denominator and model fit")
    # Panel a: Palawan mosaic + single 1-km cell zoom (explicit ocean fill + crisp coastline!)
    ax_a1 = fig.add_axes([0.075, 0.604, 0.198, 0.286])
    ax_a2 = fig.add_axes([0.296, 0.604, 0.182, 0.286])
    ax_a1.set_facecolor("#C5DDF0")
    ax_a2.set_facecolor("#C5DDF0")

    ch_full = np.where(npz["full_ch"] < 0, np.nan, npz["full_ch"])
    lon0, lon1, lat0, lat1 = npz["full_bounds"]
    xs_f = np.linspace(lon0, lon1, ch_full.shape[1])
    ys_f = np.linspace(lat1, lat0, ch_full.shape[0])
    ch_cmap = trunc_cmap("viridis", 0.08, 0.90)
    levels = np.linspace(0, 40, 11)
    ax_a1.contourf(xs_f, ys_f, np.isfinite(ch_full).astype(float), levels=[0.5, 1.5], colors=["#EFECE4"], zorder=1)
    cf = ax_a1.contourf(xs_f, ys_f, ch_full, levels=levels, cmap=ch_cmap, extend="max", antialiased=False, zorder=2)
    land_mask_f = np.isfinite(ch_full).astype(float)
    ax_a1.contour(xs_f, ys_f, land_mask_f, levels=[0.5], colors="#2C3E4C", linewidths=0.80, zorder=3.5)

    px0, px1 = int(math.floor((lon0 + 180) * 120)), int(math.ceil((lon1 + 180) * 120))
    py0, py1 = int(math.floor((90 - lat1) * 120)), int(math.ceil((90 - lat0) * 120))
    for px in range(px0, px1 + 1):
        ax_a1.axvline(px / 120.0 - 180.0, color="white", lw=GRID_LW, alpha=0.58, zorder=3.0)
    for py in range(py0, py1 + 1):
        ax_a1.axhline(90.0 - py / 120.0, color="white", lw=GRID_LW, alpha=0.58, zorder=3.0)

    clon0, clon1, clat0, clat1 = npz["cell_bounds"]
    ax_a1.add_patch(Rectangle((clon0, clat0), clon1 - clon0, clat1 - clat0, fill=False, edgecolor="#E63946", lw=DATA_LW, zorder=6))
    ax_a1.scatter(sites["Longitude"], sites["Latitude"], s=8 + sites["Species_richness"] * 0.65, c="#FFFFFF", edgecolor="#11181C", lw=GRID_LW, alpha=0.88, zorder=5)
    fig.text(.075, .928, "1-km grid over 10-m canopy", fontsize=TICK)
    ax_a1.set_xlim(lon0, lon1)
    ax_a1.set_ylim(lat0, lat1)
    ax_a1.set_xticks([118.86, 118.94])
    ax_a1.set_xticklabels(["118.86\u00b0E", "118.94\u00b0"], fontsize=TICK)
    ax_a1.set_yticks([10.12, 10.17, 10.22])
    ax_a1.set_yticklabels(["10.12\u00b0N", "10.17\u00b0", "10.22\u00b0"], fontsize=TICK)
    ax_a1.set_aspect(1 / np.cos(np.deg2rad((lat0 + lat1) / 2)), anchor="N")
    ax_a1.set_title("70 study plots", fontsize=TITLE, loc="left", pad=5)

    ch_z = np.where(npz["zoom_ch"] < 0, np.nan, npz["zoom_ch"])
    zlon0, zlon1, zlat0, zlat1 = npz["zoom_bounds"]
    xs_z = np.linspace(zlon0, zlon1, ch_z.shape[1])
    ys_z = np.linspace(zlat1, zlat0, ch_z.shape[0])
    ax_a2.contourf(xs_z, ys_z, np.isfinite(ch_z).astype(float), levels=[0.5, 1.5], colors=["#EFECE4"], zorder=1)
    ax_a2.contourf(xs_z, ys_z, ch_z, levels=levels, cmap=ch_cmap, extend="max", antialiased=False, zorder=2)
    land_mask_z = np.isfinite(ch_z).astype(float)
    ax_a2.contour(xs_z, ys_z, land_mask_z, levels=[0.5], colors="#2C3E4C", linewidths=0.85, zorder=3.5)
    fig.text(.075, .470, "Cell natural cover 0.97–0.98   ·   Plot size shows avian richness", fontsize=TICK)
    ax_a2.add_patch(Rectangle((clon0, clat0), clon1 - clon0, clat1 - clat0, fill=False, edgecolor="#E63946", lw=1.35, ls="--", zorder=5))
    in_cell = sites[(sites["Longitude"] >= clon0) & (sites["Longitude"] <= clon1) & (sites["Latitude"] >= clat0) & (sites["Latitude"] <= clat1)].copy()
    ax_a2.scatter(in_cell["Longitude"], in_cell["Latitude"], s=18 + in_cell["Species_richness"] * 1.9, facecolor="#FFEDDF", edgecolor="#11181C", lw=0.75, zorder=6)
    lo_r = in_cell.loc[in_cell["Species_richness"].idxmin()]
    hi_r = in_cell.loc[in_cell["Species_richness"].idxmax()]
    ax_a2.annotate(f"{int(lo_r.Species_richness)} spp\n{int(lo_r.canopy_10m)} m", xy=(lo_r.Longitude, lo_r.Latitude), xytext=(clon1 - 0.0025, clat0 - 0.00265), fontsize=TICK, fontweight="bold", arrowprops=dict(arrowstyle="-", lw=0.6, color="#11181C"), bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=8)
    ax_a2.annotate(f"{int(hi_r.Species_richness)} spp\n{int(hi_r.canopy_10m)} m", xy=(hi_r.Longitude, hi_r.Latitude), xytext=(clon0 + 0.0020, clat1 + 0.0010), fontsize=TICK, fontweight="bold", arrowprops=dict(arrowstyle="-", lw=0.6, color="#11181C"), bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=8)
    ax_a2.set_xlim(zlon0, zlon1)
    ax_a2.set_ylim(zlat0, zlat1)
    ax_a2.set_xticks([])
    ax_a2.set_yticks([])
    ax_a2.set_aspect(1 / np.cos(np.deg2rad((zlat0 + zlat1) / 2)), anchor="N")
    ax_a2.set_title("One 1-km cell", fontsize=TITLE, loc="left", pad=5)
    canopy_r = sites["Species_richness"].corr(sites["canopy_10m"])
    cover_r = sites["Species_richness"].corr(sites["H_nat_1km"])
    fig.text(.075, .492, f"All {len(sites)} plots: r = {canopy_r:+.3f} at 10 m, {cover_r:+.3f} at 1 km", fontsize=TICK)

    # Unobscured land/sea locator uses the same full-extent shoreline as the canopy map.
    locator = fig.add_axes([.297, .610, .070, .073])
    locator.set_facecolor("#C5DDF0")
    locator.contourf(xs_f, ys_f, land_mask_f, levels=[.5, 1.5], colors=["#EFECE4"])
    locator.contour(xs_f, ys_f, land_mask_f, levels=[.5], colors="#2C3E4C", linewidths=.65)
    locator.add_patch(Rectangle((clon0, clat0), clon1-clon0, clat1-clat0, fill=False, ec="#B84A39", lw=.85))
    locator.set(xticks=[], yticks=[], aspect=1 / np.cos(np.deg2rad((lat0 + lat1)/2)))
    fig.text(.373, .650, "Palawan", fontsize=TICK, weight="bold")
    fig.text(.373, .630, "Cell location", fontsize=TICK)
    cax_a = fig.add_axes([0.078, 0.568, 0.397, 0.015])
    cb_a = fig.colorbar(cf, cax=cax_a, orientation="horizontal", boundaries=levels)
    cb_a.solids.set_rasterized(False)
    cb_a.set_ticks([0, 10, 20, 30, 40])
    cb_a.ax.tick_params(labelsize=TICK, length=2, pad=1.2)
    cb_a.outline.set_linewidth(0.45)
    cb_a.set_label("ETH 10-m canopy height (m)", fontsize=LABEL, labelpad=1.5)

    # Panel b: Multi-target correlation ladder
    ax_b = fig.add_axes([0.733, 0.582, 0.244, 0.328])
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
    ax_b.set_yticklabels([lbl for _, lbl, _ in FEATS_FIG2], fontsize=TICK)
    ax_b.set_xlim(-0.022, 0.138)
    ax_b.set_xticks([0, 0.04, 0.08, 0.12])
    ax_b.set_xlabel("Within-study Pearson r")
    style_classic(ax_b)
    leg_b = [Line2D([0], [0], marker=mk, color="none", mfc=col, ms=3.8, label=lb) for _, col, mk, _, lb in t_spec]
    fig.text(.554, .933, "31,097 sites", fontsize=TICK)
    ax_b.legend(handles=leg_b, bbox_to_anchor=(1.04,-.17), ncol=3, columnspacing=.55, handlelength=.8, loc="upper right", frameon=False, fontsize=LABEL, handletextpad=0.25, labelspacing=0.2)

    # Panel c: Shaded ceiling tiers
    ax_c = fig.add_axes([0.083, 0.082, 0.395, 0.322])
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
    ax_c.plot(x_idx, c_min, color=STEEL, lw=DATA_LW, ls="--")
    ax_c.scatter(x_idx, c_med, s=16, color=SLATE, edgecolor="white", lw=0.4, zorder=5)
    ax_c.axhline(c_min[0], color=STEEL, lw=0.65, ls=":")
    ax_c.axhline(0.08, color=BRICK, lw=0.75, ls="--")
    ax_c.text(1.55, 0.935, "Identical-coordinate floor (10.5\u201314.6%)", fontsize=TICK, color="#4A555C", ha="center", va="center")
    ax_c.text(1.65, 0.745, "Sub-km gain (+20\u201322 pp)", fontsize=TICK, color=STEEL, fontweight="bold", ha="center", va="center")
    ax_c.text(1.50, 0.36, "Ecological and protocol gap (>60%)", fontsize=TICK, color="#526068", ha="center", va="center", style="italic")
    ax_c.text(2.96, 0.095, "8% reference", fontsize=TICK, color=BRICK, ha="right", va="bottom")
    ax_c.text(1.50, 0.038, "Realized R\u00b2 envelope (0.7\u20133.3%)", fontsize=TICK, color=TEAL, fontweight="bold", ha="center", va="bottom")
    ax_c.set_xticks(x_idx)
    ax_c.set_xticklabels(["1 km\nEarthEnv", "100 m\ngrid", "10 m\nfoundation", "Exact\ncoords"], fontsize=TICK)
    ax_c.set_xlim(-0.08, 3.08)
    ax_c.set_ylim(0, 1.0)
    ax_c.set_yticks([0, 0.25, 0.50, 0.75, 1.0])
    ax_c.set_ylabel("Within-study variance share (R\u00b2)")
    style_classic(ax_c)

    # Panel d: Denominator nuisance bar chart
    ax_d = fig.add_axes([0.735, 0.082, 0.237, 0.322])
    sp = smax["SpatialBlock_Full31k"]
    cats = [
        "Study maximum\nLog richness, site",
        "Scaled richness\nNuisance, study",
        "Scaled abundance\nNuisance, study",
        "Scaled richness\nNuisance, site",
        "Scaled abundance\nNuisance, site",
        "Scaled abundance\nM5, cross-study",
        "Scaled richness\nM5, cross-study",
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
        ax_d.text(vi + 1.4, yi, f"{vi:.1f}%", va="center", ha="left", fontsize=TICK, fontweight="bold" if vi > 35 else "normal")
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels(cats, fontsize=TICK)
    ax_d.set_xlim(0, 94)
    ax_d.set_xlabel("Explained variance share (%)")
    style_classic(ax_d)
    fig.text(.083, .019, "Envelope guides at 100 m and exact coordinates: 2.2% and 3.25%.", fontsize=TICK)
    return fig

if __name__ == "__main__":
    finish(fig2_variant_a(*load_fig2_data()), "fig2")
