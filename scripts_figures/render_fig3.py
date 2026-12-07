from line10_fig_style_lock import T1, canvas, style_classic, finish, header, TICK, LABEL, GRID_LW, DATA_LW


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


FIG3_MODELS = [
    ("B5_TheoryFactorized_CHANS_Distillation", "B5 CHANS distil."),
    ("B3_NaiveBuffer_GBDT", "B3: Buffer GBDT"),
    ("B2_StaticLocal_GBDT", "B2: Static local GBDT"),
    ("B4_Metacommunity_RescueKernel", "B4 Rescue-kernel LMM"),
    ("B1_GLOBIO_PREDICTS_LMM", "B1 PREDICTS/GLOBIO"),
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
    fig = canvas(163)

    header(fig, .021, .961, "a", "1-km abundance benchmark")
    header(fig, .525, .961, "b", "Landscape percolation at 25 km")
    fig.text(.555, .929, "31,097 sites", fontsize=TICK)
    header(fig, .021, .429, "c", "Cropland contrasts across the 40% natural-habitat threshold")
    # Panel a: Horizontal dot-whisker benchmark
    ax_a = fig.add_axes([0.221, 0.610, 0.264, 0.292])
    ax_a.axvline(0, color="#4A545C", lw=0.75, ls="--", zorder=1)
    ax_a.axvspan(0, 0.06, color="#E6F2F0", alpha=0.6, lw=0, zorder=0)
    ys = np.arange(len(FIG3_MODELS))[::-1]
    for yi, (mk, lbl) in zip(ys, FIG3_MODELS):
        row = b_cs.loc[mk]
        pr2, psd, wr2 = float(row["pooled_R2"]), float(row["pooled_R2_fold_sd"]), float(row["within_study_R2"])
        ax_a.errorbar(pr2, yi + 0.16, xerr=psd, fmt="o", color=STEEL if mk != "B5_TheoryFactorized_CHANS_Distillation" else TEAL, ms=4.2, elinewidth=DATA_LW, capsize=0, mec="white", mew=0.35, zorder=4)
        ax_a.scatter([wr2], [yi - 0.16], s=18, marker="D", facecolor="white", edgecolor=OCHRE, lw=0.95, zorder=5)
        if mk in ("B5_TheoryFactorized_CHANS_Distillation", "Nystrom_SBM", "Nystrom_BTM"):
            ax_a.text(0.185, yi + 0.14, signed(pr2), ha="right", va="center", fontsize=TICK, color=TEAL if pr2 > 0 else "#4A545C", fontweight="bold" if pr2 > 0 else "normal")
    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([lbl for _, lbl in FIG3_MODELS], fontsize=TICK)
    ax_a.set_xlim(-0.46, 0.195)
    ax_a.set_xticks([-0.4, -0.2, 0.0, 0.15])
    ax_a.set_xticklabels(["\u22120.4", "\u22120.2", "0", "+0.15"])
    ax_a.set_ylim(-0.6, 7.6)
    ax_a.set_xlabel("Cross-study prediction R\u00b2")
    style_classic(ax_a)
    ax_a.spines["left"].set_visible(False)
    ax_a.tick_params(axis="y", length=0)
    leg_a = [
        Line2D([0], [0], marker="o", color=STEEL, lw=0.9, ms=3.8, label="Pooled \u00b1 1 fold s.d."),
        Line2D([0], [0], marker="D", color="none", mfc="white", mec=OCHRE, mew=0.95, ms=3.6, label="Within-study R\u00b2"),
    ]
    ax_a.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.05, -0.25), ncol=2, frameon=False, fontsize=LABEL, handletextpad=0.25, columnspacing=0.8)

    # Panel b: Dual-axis 25-km percolation curves
    ax_b = fig.add_axes([0.607, 0.610, 0.295, 0.292])
    ax_b2 = ax_b.twinx()
    xh = giant["h_mean"].to_numpy() * 100.0
    ax_b.axvspan(20, 40, color="#F3EFE9", alpha=0.85, lw=0, zorder=0)
    ax_b.axvline(20.5, color="#7A868E", lw=0.75, ls=":", zorder=1)
    ax_b.axvline(40.0, color=BRICK, lw=0.75, ls="--", zorder=1)
    ax_b.fill_between(xh, giant["ci_low"], giant["ci_high"], color=TEAL, alpha=0.18, lw=0, zorder=2)
    ax_b.plot(xh, giant["mean"], color=TEAL, lw=1.45, zorder=4, label="Giant component")
    ax_b2.fill_between(xh, edge["ci_low"], edge["ci_high"], color=BRICK, alpha=0.14, lw=0, zorder=2)
    ax_b2.plot(xh, edge["mean"], color=BRICK, lw=DATA_LW, ls="--", zorder=4, label="Edge density")
    ax_b.text(22.0, 0.88, "20\u201340%\ntransition", fontsize=TICK, color="#556068", va="top")
    ax_b2.annotate("Peak: 0.216\n(35\u201340%)", xy=(37.3, 0.2164), xytext=(52, 0.238), fontsize=TICK, color=BRICK, fontweight="bold", arrowprops=dict(arrowstyle="-", color=BRICK, lw=0.65))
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
    ax_b2.spines["right"].set_color("#2B3236")
    ax_b.spines["left"].set_color("#2B3236")

    # Panel c: Grouped vertical point-interval cropland reversal (3 strata)
    ax_c = fig.add_axes([0.098, 0.122, 0.875, 0.273])
    strata = [("All", "Global (n = 31,097)"), ("Tropical", "Tropical (n = 12,279)"), ("Non-tropical", "Non-tropical (n = 18,818)")]
    ax_c.axhline(0, color="#4A545C", lw=0.75, ls="--", zorder=1)
    offsets = {("below", "expansion"): -0.27, ("below", "intensification"): -0.09, ("above", "expansion"): +0.09, ("above", "intensification"): +0.27}
    for si, (sk, slbl) in enumerate(strata):
        cx = si * 1.15
        if si > 0:
            ax_c.axvline(cx - 0.575, color="#DFE4E8", lw=GRID_LW, ls="-")
        for hab in ("below", "above"):
            for eff in ("expansion", "intensification"):
                r = crop40.loc[(sk, hab, eff)]
                x = cx + offsets[(hab, eff)]
                est, lo, hi = float(r["estimate"]), float(r["ci_low"]), float(r["ci_high"])
                col = STEEL if eff == "expansion" else BRICK
                mk = "o" if hab == "below" else "s"
                mfc = col if hab == "below" else "white"
                ax_c.vlines(x, lo, hi, color=col, lw=DATA_LW, zorder=3)
                ax_c.scatter([x], [est], s=28, marker=mk, facecolor=mfc, edgecolor=col, lw=1.1, zorder=5)
        rev = crop40.loc[(sk, "upper_minus_lower", "reversal_shift")]
        shift_v, p_v = float(rev["estimate"]), float(rev["wald_p"])
        ax_c.text(cx, 0.31, f"\u0394 = {signed(shift_v)}\n{fmt_p(p_v)}", ha="center", va="bottom", fontsize=TICK, fontweight="bold" if sk == "Tropical" else "normal", color=BRICK if sk == "Tropical" else SLATE)
    ax_c.set_xticks([si * 1.15 for si in range(3)])
    ax_c.set_xticklabels([s[1] for s in strata], fontsize=TICK, fontweight="bold")
    ax_c.set_xlim(-0.55, 2.85)
    ax_c.set_ylim(-0.62, 0.49)
    ax_c.set_ylabel("Scaled richness contrast (study FE)")
    style_classic(ax_c, hgrid=True)
    leg_c = [
        Line2D([0], [0], marker="o", color=STEEL, mfc=STEEL, lw=0, ms=4.5, label="Expansion (<40% nat.)"),
        Line2D([0], [0], marker="s", color=STEEL, mfc="white", mew=1.1, lw=0, ms=4.5, label="Expansion (\u226540% nat.)"),
        Line2D([0], [0], marker="o", color=BRICK, mfc=BRICK, lw=0, ms=4.5, label="Intensification (<40% nat.)"),
        Line2D([0], [0], marker="s", color=BRICK, mfc="white", mew=1.1, lw=0, ms=4.5, label="Intensification (\u226540% nat.)"),
    ]
    ax_c.legend(handles=leg_c, loc="lower center", bbox_to_anchor=(0.50, -0.45), ncol=2, frameon=False, fontsize=LABEL, handletextpad=0.3, columnspacing=0.9)
    return fig

if __name__ == "__main__":
    finish(fig3_variant_a(*load_fig3_data()), "fig3")
