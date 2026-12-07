from line10_fig_style_lock import T2, canvas, style_classic, finish, header, threshold_labels, TICK, LABEL, TITLE, DATA_LW


from matplotlib.lines import Line2D

import numpy as np
import pandas as pd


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
    fig = canvas(203)

    header(fig, .021, .967, "a", "Spatial ceilings and realized within-study prediction")
    header(fig, .021, .676, "b", "Model performance across study and spatial holdouts")
    header(fig, .021, .354, "c", "GPS precision and habitat threshold")
    header(fig, .550, .354, "d", "BioTIME 2.0 transfer beyond 10 km")
    fig.text(.051, .650, "Solid lines show cross-study holdouts. Dashed lines show spatial-block holdouts.", fontsize=TICK)
    # Panel a: Ceiling vs realized + zoom inset
    ax_a = fig.add_axes([0.085, 0.755, 0.395, 0.173])
    c_cs = ceil[ceil["regime"] == "CrossStudy_NEE2026"]
    parts = ["Grid_1km_EarthEnv", "Grid_100m_Pixel", "Grid_10m_Pixel", "Exact_Reported_Coords"]
    x_p = np.arange(len(parts))
    for (tk, tlbl, _), col, mk in zip(TARGETS_P2, t_cols, t_mks):
        ys = [float(c_cs[(c_cs["target"] == tk) & (c_cs["partition"] == p)]["within_study_R2_ceiling"].iloc[0]) for p in parts]
        ax_a.plot(x_p, ys, color=col, lw=DATA_LW, marker=mk, ms=3.8, mfc=col, mec="white", mew=0.35, label=tlbl)
    ax_a.axhspan(0.895, 1.0, color="#ECEFF2", lw=0, zorder=0)
    ax_a.axhline(0.08, color=BRICK, lw=0.75, ls="--")
    ax_a.text(1.5, 0.945, "Identical-coord floor (10.5\u201314.6%)", ha="center", va="center", fontsize=TICK, color="#4A545C")
    ax_a.text(0.05, 0.095, "8% ref.", fontsize=TICK, color=BRICK, va="bottom")
    ax_a.set_xticks(x_p)
    ax_a.set_xticklabels(["1 km", "100 m", "10 m", "Exact"], fontsize=TICK)
    ax_a.set_ylim(0, 1.02)
    ax_a.set_ylabel("Within-study R\u00b2 ceiling")
    style_classic(ax_a)
    ax_a.legend(loc="lower right", bbox_to_anchor=(0.98, 0.06), frameon=False, fontsize=LABEL, handletextpad=0.3, labelspacing=0.18)
    # Realized performance, shown on an expanded scale.
    ax_in = fig.add_axes([0.607, 0.755, 0.355, 0.173])
    ax_in.set_ylabel("Realized within-study R²")
    ax_in.axhline(0.08, color=BRICK, lw=0.7, ls="--")
    ax_in.axhline(0.0, color="#6A747C", lw=0.55)
    for ti, ((tk, _, sh), col, mk) in enumerate(zip(TARGETS_P2, t_cols, t_mks)):
        w_b5 = float(bench.loc[("CrossStudy_NEE2026", "B5_TheoryFactorized_CHANS_Distillation", tk), "within_study_R2"])
        w_m5 = float(bench.loc[("CrossStudy_NEE2026", "P2_M5_10m_Hybrid_Distillation", tk), "within_study_R2"])
        w_gp = float(prec.loc[("CrossStudy_NEE2026", "HighPrec_GPS", "P2_M5_10m_Hybrid_Distillation", tk), "within_study_R2"])
        ax_in.plot([0, 1, 2], [w_b5, w_m5, w_gp], color=col, lw=DATA_LW, marker=mk, ms=3.2)
    ax_in.set_xticks([0, 1, 2])
    ax_in.set_xticklabels(["1km B5", "10m M5", "GPS M5"], fontsize=TICK)
    ax_in.set_ylim(-0.012, 0.088)
    ax_in.set_yticks([0.0, 0.04, 0.08])
    ax_in.tick_params(labelsize=TICK)

    style_classic(ax_in)

    # Panel b: 3-column paired model ladder (share y on col 1 & 2, generous gap before col 3!)
    b_rects = [
        [0.090, 0.462, 0.25, 0.157],
        [0.396, 0.462, 0.25, 0.157],
        [0.723, 0.462, 0.25, 0.157],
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
            ax_b.plot(xp_l, yp_p, color=col, lw=DATA_LW, ls=ls, marker="o", ms=3.2, mfc="white", mec=col, mew=0.85)
            ax_b.plot(xp_l, yp_w, color=SLATE, lw=DATA_LW, ls=ls, marker="D", ms=3.0, mfc=SLATE if reg == "CrossStudy_NEE2026" else "white", mec=SLATE, mew=0.8)
        pw = float(pairs.loc[("CrossStudy_NEE2026", tk, "P2_M5_10m_Hybrid_Distillation", "B5_TheoryFactorized_CHANS_Distillation", "within_study_R2"), "wilcoxon_p"])
        if ti < 2:
            ax_b.text(0.5, -0.24, f"M5\u2212B5: {fmt_p(pw)}", transform=ax_b.transAxes, ha="center", va="bottom", fontsize=TICK, color=SLATE, fontweight="bold")
            ax_b.set_ylim(-0.06, 0.08)
        else:
            ax_b.text(0.5, -0.24, f"M5\u2212B5: {fmt_p(pw)}", transform=ax_b.transAxes, ha="center", va="bottom", fontsize=TICK, color=SLATE, fontweight="bold")
            ax_b.set_ylim(-0.085, 0.315)
        ax_b.set_xticks(xm)
        ax_b.set_xticklabels([s for _, s in LADDER_P2], fontsize=TICK)
        ax_b.set_title(tlbl, fontsize=TITLE, fontweight="bold", color=col, pad=3)
        if ti == 0:
            ax_b.set_ylabel("Out-of-sample R\u00b2", fontsize=LABEL)
        elif ti == 1:
            ax_b.set_yticklabels([])
        style_classic(ax_b)
    leg_b = [
        Line2D([0], [0], marker="o", color=SLATE, mfc="white", ms=3.5, lw=0.9, label="Pooled R\u00b2"),
        Line2D([0], [0], marker="D", color=SLATE, mfc=SLATE, ms=3.3, lw=0.9, label="Within R\u00b2 (CrossStudy)"),
        Line2D([0], [0], marker="D", color=SLATE, mfc="white", ls="--", ms=3.3, lw=0.9, label="Within R\u00b2 (SpatialBlock)"),
    ]
    fig.legend(handles=leg_b, loc="center", bbox_to_anchor=(0.50, 0.400), ncol=3, frameon=False, fontsize=LABEL, handletextpad=0.25, columnspacing=0.7)

    # Panel c (stacked): Top = Coordinate-precision falsification; Bottom = in-sample 500-m slope ratios
    ax_c1 = fig.add_axes([0.096, 0.216, 0.384, 0.091])
    ax_c2 = fig.add_axes([0.096, 0.070, 0.384, 0.096])
    ax_c1.axhline(0, color="#5A646C", lw=0.65, ls="--")
    xt = np.arange(3)
    for ti, ((tk, _, sh), col) in enumerate(zip(TARGETS_P2, t_cols)):
        d_gps = float(prec.loc[("CrossStudy_NEE2026", "HighPrec_GPS", "P2_M5_10m_Hybrid_Distillation", tk), "within_study_R2"]) - float(prec.loc[("CrossStudy_NEE2026", "HighPrec_GPS", "B5_TheoryFactorized_CHANS_Distillation", tk), "within_study_R2"])
        d_crs = float(prec.loc[("CrossStudy_NEE2026", "Coarse_Rounded", "P2_M5_10m_Hybrid_Distillation", tk), "within_study_R2"]) - float(prec.loc[("CrossStudy_NEE2026", "Coarse_Rounded", "B5_TheoryFactorized_CHANS_Distillation", tk), "within_study_R2"])
        ax_c1.bar(ti - 0.17, d_gps, width=0.30, color=col, edgecolor="none", label="Precise GPS" if ti == 0 else "")
        ax_c1.bar(ti + 0.17, d_crs, width=0.30, facecolor="white", edgecolor=col, lw=1.0, hatch="///", label="Coarse coords" if ti == 0 else "")
        ax_c1.text(ti - 0.17, d_gps + 0.002, signed(d_gps), ha="center", va="bottom", fontsize=TICK, color=col, fontweight="bold")
        ax_c1.text(ti + 0.17, d_crs - (0.003 if d_crs < 0 else -0.002), signed(d_crs), ha="center", va="top" if d_crs < 0 else "bottom", fontsize=TICK, color="#4A545C")
    ax_c1.set_xticks(xt)
    ax_c1.set_xticklabels([s for _, _, s in TARGETS_P2], fontsize=TICK)
    ax_c1.set_ylim(-0.025, 0.052)
    ax_c1.set_ylabel("\u0394Within R\u00b2\n(M5 \u2212 B5)", fontsize=LABEL)
    style_classic(ax_c1)
    ax_c1.legend(bbox_to_anchor=(0., 1.03), loc="lower left", borderaxespad=0., ncol=2, columnspacing=.7, frameon=False, fontsize=LABEL, handlelength=1.1)

    # Bottom c2: H* = 25% in-sample slope ratios (OOF hinge Delta R2 <= 0 across 18 tests)
    ratios = [float(hinge.loc[("wc_nat_500m", tk), "slope_ratio_below_vs_above"]) for tk, _, _ in TARGETS_P2]
    y_h = np.arange(3)[::-1]
    ax_c2.barh(y_h, ratios, height=0.55, color=t_cols, alpha=0.86)
    ax_c2.axvline(1.0, color="#6A747C", lw=0.65, ls="--")
    for yi, rv in zip(y_h, ratios):
        ax_c2.text(rv + 0.12, yi, f"{rv:.2f}\u00d7", va="center", ha="left", fontsize=TICK, fontweight="bold", color=SLATE)
    fig.text(.096, .172, "   ·   ".join(threshold_labels()), fontsize=TICK, weight="bold")
    ax_c2.set_yticks(y_h)
    ax_c2.set_yticklabels([s for _, _, s in TARGETS_P2], fontsize=TICK)
    ax_c2.set_xlim(0, 7.1)
    ax_c2.set_xlabel("In-sample slope ratio (500 m)", fontsize=LABEL)
    style_classic(ax_c2)

    # Panel d: BioTIME 2.0 zero-shot dumbbell shift (>10 km)
    ax_d = fig.add_axes([0.708, 0.124, 0.259, 0.200])
    ax_d.axvline(0, color="#5A646C", lw=0.7, ls="--", zorder=1)
    rows_bt = [("All (102)", float(zs_strict.loc["ZS_1km_EarthEnv_Ridge", "within_study_R2"]), float(zs_strict.loc["ZS_10m_Hybrid_RS_Distillation", "within_study_R2"]), True)]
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
        ax_d.text(max(v1, v10) + 0.008, yi, signed(v10 - v1), va="center", ha="left", fontsize=TICK, fontweight="bold" if is_all else "normal", color=TEAL if v10 > v1 else BRICK)
    zp = zpair_s.loc["ZS_10m_Hybrid_RS_Distillation"]
    ax_d.text(-0.51, -0.32, f"Overall \u0394 = {signed(float(zp['model_minus_1km']), 4)}\n95% CI [{signed(float(zp['ci_low']), 3)}, {signed(float(zp['ci_high']), 3)}]\n{fmt_p(float(zp['wilcoxon_p']))}", transform=ax_d.transAxes, ha="left", va="center", fontsize=TICK, color=TEAL, fontweight="bold")
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([r[0] for r in rows_bt], fontsize=TICK)
    ax_d.set_xlim(-0.20, 0.175)
    ax_d.set_xlabel("Within-study R\u00b2, log richness")
    style_classic(ax_d)
    leg_d = [
        Line2D([0], [0], marker="o", color="none", mfc="white", mec=SLATE, mew=0.95, ms=4.0, label="1-km EarthEnv"),
        Line2D([0], [0], marker="D", color="none", mfc=TEAL, mec="white", mew=0.4, ms=4.2, label="10-m Hybrid RS"),
    ]
    ax_d.legend(handles=leg_d, loc="upper right", bbox_to_anchor=(1.09, -.32), frameon=False, fontsize=LABEL, handletextpad=0.25)
    return fig

if __name__ == "__main__":
    finish(fig4_variant_a(*load_fig4_data()), "fig4")
