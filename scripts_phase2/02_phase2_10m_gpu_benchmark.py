"""
Phase 2 Line 10 Master GPU Benchmark, Dual-Scale Ceiling & Zero-Shot Validation Suite.
Runs on spark-04 (NVIDIA GB10 GPU, 128 GB unified RAM, 0.00 CU).

Strictly leak-free evaluation under the EXACT frozen Phase 1 outer folds:
  - CrossStudy_NEE2026: 24,861 sites / 445 studies (exact published Nystrom et al. 2026 SBM folds)
  - SpatialBlock_Full31k: 31,097 sites / 718 studies (exact 5 deg x 5 deg spatial blocks)

Outputs written to /home/chenchen/paper10_biodiversity_10m/results/:
  1. dual_scale_spatial_ceiling.csv & .json (Exact coords vs 10m vs 100m vs 1km variance bounds)
  2. phase2_benchmark_summary.csv (All Phase 1 + Phase 2 models across 3 targets x 2 regimes)
  3. phase2_paired_significance.csv (Paired per-study MSE Wilcoxon + 2,000-study bootstrap 95% CIs)
  4. phase2_coord_precision_stratified.csv (HighPrec_GPS vs Coarse_Rounded study stratification)
  5. phase2_percolation_10m_vs_1km.csv & .json (10-m micro-habitat percolation & Tropical reversal)
  6. biotime2_zeroshot_validation.csv & biotime2_zeroshot_stratified.csv (PREDICTS -> BioTIME 2.0)
  7. oof_phase2_CrossStudy_NEE2026.parquet & oof_phase2_SpatialBlock_Full31k.parquet
  8. phase2_run_audit.json (exact seeds, hashes, device, runtime, zero-leakage assertions)
"""
import gc
import hashlib
import json
import math
import os
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg, optimize, stats
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths & Constants (100% aligned with Phase 1 benchmark_common.py)
# ---------------------------------------------------------------------------
BASE = Path("/home/chenchen/paper10_biodiversity_10m")
IN_DIR = BASE / "inputs"
OUT_DIR = BASE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [
    "Scaled_Geometric_mean_abundance",
    "Scaled_Species_richness",
    "log1p_Species_richness",
]
LU = [
    f"{lu}_{i} use"
    for lu in ["Primary vegetation", "Secondary vegetation", "Cropland", "Pasture"]
    for i in ["Minimal", "Light", "Intense"]
    if (lu, i) != ("Primary vegetation", "Minimal")
] + ["Urban_All uses"]
CORE = [
    "Pop_density_10km_log", "Road_density_10km_log", "Annual_mean_temp_1km",
    "Temp_seasonality_1km", "Annual_precip_1km", "Precip_seasonality_1km",
    "Elevation_1km", "Terrain_roughness_1km",
]
ENV = CORE + [
    "Max_temp_warmest_month_1km", "Min_temp_coldest_month_1km",
    "Precip_wettest_month_1km", "Precip_driest_month_1km", "Slope_1km",
    "Terrain_ruggedness_index_1km", "aridity_dm_1km",
]
CTX = ["Biome", "Realm", "UN_subregion", "Wilderness_area", "Hotspot", "Study_common_taxon"]
PROTO_CAT = ["Rank_of_study_common_taxon", "Sampling_method"]
RAW_LOG = [
    "Sampling_effort", "Max_linear_extent_metres",
    "Years_since_fragmentation_or_conversion",
    "Habitat_patch_area_square_metres", "Km_to_nearest_edge_of_habitat",
]
PROTO = [
    "log_Sampling_effort", "Rescaled_sampling_effort",
    "log_Max_linear_extent_metres", "missing_Max_linear_extent_metres",
]
RAD = [1, 3, 5, 10, 25, 50]
RAW_1KM = [f"H_{name}_{r}km" for name in ["nat", "wood", "crop", "urb"] for r in RAD]
KERN_1KM = (
    [f"rescue_exp_{r}km" for r in [2, 5, 15, 30]]
    + [f"rescue_contrast_{r}km" for r in [5, 15, 30]]
    + ["woody_rescue_15km", "percolation_giant_25km", "percolation_cohesion_25km",
       "percolation_n_patches_25km", "local_in_giant_25km"]
    + [f"{k}_{r}km" for k in ["edge_density", "nat_std"] for r in [10, 25]]
    + [f"H_shannon_{r}km" for r in RAD]
)
DENS = [f"{k}_density_{r}km_log" for k in ["Pop", "Road"] for r in [1, 10, 50]]
CHANS_1KM = DENS + [f"pop_vel_{r}km" for r in [1, 10, 50]] + [
    f"{k}_{v}" for v in RAW_LOG[2:] for k in ["log", "missing"]
]
LANDCAT = ["Predominant_land_use", "Use_intensity"]

# 10-m Feature Groups
AEF_10M = [f"aef_10m_A{i:02d}" for i in range(64)]
AEF_150M = [f"aef_150m_A{i:02d}" for i in range(64)]
AEF_GEOM = [
    "aef_norm_10m", "aef_norm_50m", "aef_norm_150m", "aef_norm_500m",
    "aef_disp_50m", "aef_disp_150m", "aef_disp_500m",
    "aef_cos_50m", "aef_cos_150m", "aef_cos_500m",
    "aef_l2dist_50m", "aef_l2dist_150m", "aef_l2dist_500m",
    "aef_drift_17_20",
]
CANOPY_10M = [
    "canopy_10m", "canopy_mean_50m", "canopy_mean_150m", "canopy_mean_500m",
    "canopy_std_150m", "canopy_std_500m",
    "canopy_edge_50m", "canopy_edge_150m", "canopy_edge_500m", "canopy_cv_150m",
]
WC_10M_NUM = [
    "wc_nat_50m", "wc_nat_150m", "wc_nat_500m",
    "wc_tree_50m", "wc_tree_150m", "wc_tree_500m",
    "wc_crop_50m", "wc_crop_150m", "wc_crop_500m",
    "wc_urb_50m", "wc_urb_150m", "wc_urb_500m",
    "wc_edge_std_50m", "wc_edge_std_150m", "wc_edge_std_500m",
    "wc_shannon_150m", "wc_nat_contrast_50_500m",
]
WC_CLASSES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
STRUCT_10M = CANOPY_10M + WC_10M_NUM + [f"wc_is_{c}" for c in WC_CLASSES] + ["missing_canopy_10m", "missing_aef_10m"]

# Shared 1-km features present in BOTH PREDICTS and BioTIME 2.0 for zero-shot transfer
SHARED_1KM_RS = (
    [f"{nm}_{r}km" for r in [1, 3, 5, 10, 25] for nm in ("H_nat", "H_wood", "H_crop", "H_urb", "H_shannon")]
    + [f"rescue_exp_{ell}km" for ell in (2, 5, 15)]
    + ["nat_std_10km", "nat_std_25km"]
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Exact Phase 1 Metrics & Paired Study Inference (verbatim match to Phase 1)
# ---------------------------------------------------------------------------
def center_by_group(arr: np.ndarray, groups: np.ndarray) -> np.ndarray:
    _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    if arr.ndim == 1:
        s = np.bincount(inv, weights=arr)
        return arr - (s / cnt)[inv]
    out = np.empty_like(arr, dtype=np.float64)
    for j in range(arr.shape[1]):
        s = np.bincount(inv, weights=arr[:, j])
        out[:, j] = arr[:, j] - (s / cnt)[inv]
    return out


def study_scores(df: pd.DataFrame, target: str, pred_col: str) -> pd.DataFrame:
    rows = []
    for ss, d in df.groupby("SS", sort=True):
        y = d[target].to_numpy(dtype=np.float64)
        p = d[pred_col].to_numpy(dtype=np.float64)
        n = len(y)
        a = y - y.mean()
        b = p - p.mean()

        def ties(x):
            counts = np.unique(x, return_counts=True)[1]
            return int((counts * (counts - 1) // 2).sum())

        pairs = n * (n - 1) // 2
        ty, tp = ties(y), ties(p)
        eligible = pairs - ty
        tau = stats.kendalltau(y, p).statistic if (eligible and tp < pairs) else 0.0
        balance = round(tau * np.sqrt(float(eligible) * (pairs - tp)))
        order = np.lexsort((p, y))
        cuts = np.r_[True, (np.diff(y[order]) != 0) | (np.diff(p[order]) != 0), True]
        counts = np.diff(np.flatnonzero(cuts))
        jointly_tied = int((counts * (counts - 1) // 2).sum())
        correct_strict = (pairs - ty - tp + jointly_tied + balance) // 2
        tied_p_elig = tp - jointly_tied
        correct_half = correct_strict + 0.5 * tied_p_elig
        rho = stats.spearmanr(y, p).statistic if (n >= 10 and eligible and tp < pairs) else np.nan
        fold_val = int(d["fold"].iloc[0]) if "fold" in d.columns else 0
        rows.append([
            ss, fold_val, n, y.sum(), float(y @ y), float((y - p) @ (y - p)),
            float(np.abs(y - p).sum()), float(a @ a), float((a - b) @ (a - b)),
            eligible, correct_strict, correct_half, rho,
        ])
    return pd.DataFrame(
        rows,
        columns=[
            "SS", "fold", "n", "ys", "y2", "sse", "ae", "wss", "wsse",
            "pairs", "correct", "correct_half", "rho",
        ],
    ).set_index("SS")


def aggregate_measures(df: pd.DataFrame, s: pd.DataFrame, target: str, pred_col: str) -> dict:
    v = s.sum(numeric_only=True)
    y_tot = v.y2 - (v.ys ** 2) / v.n
    return dict(
        pooled_R2=float(1.0 - v.sse / y_tot) if y_tot > 0 else np.nan,
        pooled_Spearman=float(stats.spearmanr(df[target], df[pred_col]).statistic),
        pooled_MAE=float(v.ae / v.n),
        pooled_RMSE=float(np.sqrt(v.sse / v.n)),
        within_study_R2=float(1.0 - v.wsse / v.wss) if v.wss > 0 else np.nan,
        within_study_rho_mean=float(s["rho"].mean()),
        within_study_rho_median=float(s["rho"].median()),
        within_study_pair_concordance=float(v.correct / v.pairs) if v.pairs > 0 else np.nan,
        within_study_pair_concordance_halfcredit=float(v.correct_half / v.pairs) if v.pairs > 0 else np.nan,
    )


def paired_study_test(s_model: pd.DataFrame, s_comp: pd.DataFrame, seed: int = 42) -> list:
    assert s_model.index.equals(s_comp.index)
    rng = np.random.default_rng(seed)
    boot = rng.multinomial(len(s_model), np.full(len(s_model), 1.0 / len(s_model)), size=2000).astype(float)
    out = []
    for metric, col in [("pooled_R2", "sse"), ("within_study_R2", "wsse")]:
        diff = s_comp[col].to_numpy() - s_model[col].to_numpy()
        diff = np.where(np.abs(diff) < 1e-12, 0.0, diff)
        if metric == "pooled_R2":
            den = s_model.y2.sum() - (s_model.ys.sum() ** 2) / s_model.n.sum()
            bden = boot @ s_model.y2 - (boot @ s_model.ys) ** 2 / (boot @ s_model.n)
        else:
            den = s_model.wss.sum()
            bden = boot @ s_model.wss
        delta = float(diff.sum() / den)
        lo, hi = np.quantile((boot @ diff) / bden, [0.025, 0.975])
        p = float(stats.wilcoxon(diff / s_model.n.to_numpy(), method="approx").pvalue) if np.any(diff != 0) else 1.0
        out.append((metric, delta, float(lo), float(hi), p))
    return out


# ---------------------------------------------------------------------------
# Data Loading & Feature Engineering (100% deterministic, zero target peeking)
# ---------------------------------------------------------------------------
def add_10m_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    wc = df["wc_class_10m"].to_numpy(dtype=np.float64)
    for c in WC_CLASSES:
        df[f"wc_is_{c}"] = (wc == c).astype(np.float32)
    df["missing_canopy_10m"] = df["canopy_10m"].isna().astype(np.float32)
    df["missing_aef_10m"] = df["aef_10m_A00"].isna().astype(np.float32)
    return df


def load_predicts_master() -> pd.DataFrame:
    cols = list(dict.fromkeys([
        "SSBS", "SS", "Longitude", "Latitude", *TARGETS[:2],
        "Species_richness", "Study_max_Species_richness", "Study_max_Geometric_mean_abundance",
        "Primary vegetation_Minimal use", "Ecoregion", *LU, *ENV[:-1], *CTX, *LANDCAT,
        *PROTO_CAT, *RAW_LOG, "Rescaled_sampling_effort", *DENS,
    ]))
    a = pd.read_parquet(IN_DIR / "alpha_all_species.parquet", columns=cols)
    b = pd.read_parquet(IN_DIR / "predicts_metacommunity_features.parquet")
    c = pd.read_parquet(IN_DIR / "predicts_10m_embeddings_features.parquet")
    assert len(a) == len(b) == len(c) == 31097 and a["SS"].nunique() == 718
    d = a.merge(b, on="SSBS", validate="one_to_one").merge(c, on="SSBS", validate="one_to_one")
    assert len(d) == 31097
    d[TARGETS[2]] = np.log1p(d["Species_richness"])
    for k in RAW_LOG:
        x = pd.to_numeric(d[k], errors="raise")
        if k == "Habitat_patch_area_square_metres":
            x = x.where(x >= 0)
        if k == "Km_to_nearest_edge_of_habitat":
            d["log_" + k] = np.sign(x) * np.log1p(np.abs(x))
        else:
            d["log_" + k] = np.log1p(x)
        d["missing_" + k] = x.isna().astype(np.float32)
    d["Tropical_flag"] = d["Biome"].astype(str).str.startswith("Tropical & Subtropical").astype(np.float32)
    represented = d[LU + ["Primary vegetation_Minimal use"]].sum(axis=1) > 0
    d["unrepresented_LU"] = (
        d[LANDCAT[0]].astype(str) + " / " + d[LANDCAT[1]].astype(str)
    ).where(~represented, "represented")
    d = add_10m_indicators(d)
    return d


# ---------------------------------------------------------------------------
# Part A: Exact Dual-Scale Spatial Ceiling Analysis (Exact vs 10m vs 100m vs 1km)
# ---------------------------------------------------------------------------
def compute_dual_scale_ceiling(d_master: pd.DataFrame, regime_dfs: dict) -> tuple:
    rows = []
    precision_tables = {}

    for reg_name, q in regime_dfs.items():
        lat = q["Latitude"].to_numpy(dtype=np.float64)
        lon = q["Longitude"].to_numpy(dtype=np.float64)
        ss = q["SS"].astype(str).to_numpy()

        # 5 nested equivalence partitions within each study SS
        # 1) Exact reported coordinates (rounded to 7 decimals ~ 1 cm)
        k_exact = pd.Series(ss) + "|" + np.round(lat, 7).astype(str) + "|" + np.round(lon, 7).astype(str)
        # 2) 10-m grid pixel (WebMercator 10m cell)
        R_earth = 6378137.0
        mx = R_earth * np.deg2rad(lon)
        my = R_earth * np.log(np.tan(np.pi / 4.0 + np.deg2rad(np.clip(lat, -85.0, 85.0)) / 2.0))
        k_10m = pd.Series(ss) + "|" + np.floor(mx / 10.0).astype(np.int64).astype(str) + "|" + np.floor(my / 10.0).astype(np.int64).astype(str)
        # 3) Empirical unique 10-m satellite signature (exact AlphaEarth + Canopy + WorldCover pixel)
        a0 = np.round(np.nan_to_num(q["aef_10m_A00"].to_numpy(), nan=-999.0), 5)
        a1 = np.round(np.nan_to_num(q["aef_10m_A01"].to_numpy(), nan=-999.0), 5)
        ch = np.round(np.nan_to_num(q["canopy_10m"].to_numpy(), nan=-999.0), 2)
        wc = np.round(np.nan_to_num(q["wc_class_10m"].to_numpy(), nan=-999.0), 0)
        k_10m_sig = pd.Series(ss) + "|" + a0.astype(str) + "|" + a1.astype(str) + "|" + ch.astype(str) + "|" + wc.astype(str)
        # 4) 100-m grid pixel
        k_100m = pd.Series(ss) + "|" + np.floor(mx / 100.0).astype(np.int64).astype(str) + "|" + np.floor(my / 100.0).astype(np.int64).astype(str)
        # 5) Exact EarthEnv 30-arcsec (~1 km) pixel
        px_1km = np.floor((lon + 180.0) * 120.0).astype(np.int64)
        py_1km = np.floor((90.0 - lat) * 120.0).astype(np.int64)
        k_1km = pd.Series(ss) + "|" + px_1km.astype(str) + "|" + py_1km.astype(str)

        # Study-level coordinate precision classification: fraction of sites with unique 10-m signature
        tmp = pd.DataFrame({"SS": ss, "k10": k_10m_sig.to_numpy(), "k_exact": k_exact.to_numpy(), "k1km": k_1km.to_numpy()})
        st_prec = tmp.groupby("SS").agg(
            n_sites=("k10", "size"),
            n_uniq_exact=("k_exact", "nunique"),
            n_uniq_10m=("k10", "nunique"),
            n_uniq_1km=("k1km", "nunique"),
        )
        st_prec["frac_uniq_10m"] = st_prec["n_uniq_10m"] / st_prec["n_sites"]
        st_prec["frac_uniq_1km"] = st_prec["n_uniq_1km"] / st_prec["n_sites"]
        st_prec["precision_stratum"] = np.where(st_prec["frac_uniq_10m"] > 0.80, "HighPrec_GPS", "Coarse_Rounded")
        precision_tables[reg_name] = st_prec

        partitions = [
            ("Exact_Reported_Coords", k_exact.to_numpy()),
            ("Grid_10m_Pixel", k_10m.to_numpy()),
            ("Empirical_10m_Satellite_Sig", k_10m_sig.to_numpy()),
            ("Grid_100m_Pixel", k_100m.to_numpy()),
            ("Grid_1km_EarthEnv", k_1km.to_numpy()),
        ]
        for pname, keys in partitions:
            n_cells = int(pd.Index(keys).nunique())
            frac_uniq = n_cells / len(q)
            for tar in TARGETS:
                y = q[tar].to_numpy(dtype=np.float64)
                yw = center_by_group(y, ss)
                wss = float(yw @ yw)
                # Variance strictly inside same cell within study
                yc = center_by_group(y, keys)
                intra_cell_ss = float(yc @ yc)
                ceiling_r2 = 1.0 - intra_cell_ss / wss
                rows.append(dict(
                    regime=reg_name, target=tar, partition=pname,
                    n_sites=len(q), n_studies=int(q["SS"].nunique()),
                    n_unique_cells=n_cells, frac_unique_cells=round(frac_uniq, 5),
                    intra_cell_var_fraction=round(intra_cell_ss / wss, 6),
                    within_study_R2_ceiling=round(ceiling_r2, 6),
                ))

        # Also compute 10m vs 1km ceiling split by HighPrec_GPS vs Coarse_Rounded!
        for stratum in ("HighPrec_GPS", "Coarse_Rounded"):
            st_ids = set(st_prec.index[st_prec["precision_stratum"] == stratum])
            mask = np.isin(ss, list(st_ids))
            for pname, keys in [("Empirical_10m_Satellite_Sig", k_10m_sig.to_numpy()), ("Grid_1km_EarthEnv", k_1km.to_numpy())]:
                for tar in TARGETS:
                    y = q[tar].to_numpy(dtype=np.float64)[mask]
                    yw = center_by_group(y, ss[mask])
                    yc = center_by_group(y, keys[mask])
                    wss = float(yw @ yw)
                    rows.append(dict(
                        regime=f"{reg_name}__{stratum}", target=tar, partition=pname,
                        n_sites=int(mask.sum()), n_studies=len(st_ids),
                        n_unique_cells=int(pd.Index(keys[mask]).nunique()),
                        frac_unique_cells=round(pd.Index(keys[mask]).nunique() / int(mask.sum()), 5),
                        intra_cell_var_fraction=round(float(yc @ yc) / wss, 6),
                        within_study_R2_ceiling=round(1.0 - float(yc @ yc) / wss, 6),
                    ))

    df_ceil = pd.DataFrame(rows)
    df_ceil.to_csv(OUT_DIR / "dual_scale_spatial_ceiling.csv", index=False)
    prec_summary = {}
    for reg_name, st_prec in precision_tables.items():
        prec_summary[reg_name] = {
            "n_studies_total": int(len(st_prec)),
            "n_HighPrec_GPS_studies": int((st_prec["precision_stratum"] == "HighPrec_GPS").sum()),
            "n_HighPrec_GPS_sites": int(st_prec.loc[st_prec["precision_stratum"] == "HighPrec_GPS", "n_sites"].sum()),
            "n_Coarse_Rounded_studies": int((st_prec["precision_stratum"] == "Coarse_Rounded").sum()),
            "n_Coarse_Rounded_sites": int(st_prec.loc[st_prec["precision_stratum"] == "Coarse_Rounded", "n_sites"].sum()),
            "median_frac_uniq_10m": float(st_prec["frac_uniq_10m"].median()),
            "median_frac_uniq_1km": float(st_prec["frac_uniq_1km"].median()),
        }
    (OUT_DIR / "dual_scale_spatial_ceiling.json").write_text(json.dumps(prec_summary, indent=2))
    print("\n=== PART A: DUAL-SCALE SPATIAL CEILING ===")
    sub = df_ceil[df_ceil["regime"] == "CrossStudy_NEE2026"]
    print(sub.pivot(index="partition", columns="target", values="within_study_R2_ceiling").round(4).to_string())
    print("Coordinate Precision Stratification:", json.dumps(prec_summary, indent=2), flush=True)
    return df_ceil, precision_tables


# ---------------------------------------------------------------------------
# Strict Fold-Internal Preprocessor (Zero Leakage!)
# ---------------------------------------------------------------------------
class FoldEncoder:
    """Fits numeric medians/stds and categorical one-hot levels strictly on training fold."""
    def __init__(self, df_tr: pd.DataFrame, num_cols: list, cat_cols: list = ()):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        x_num = df_tr[self.num_cols].to_numpy(dtype=np.float64)
        self.med = np.nanmedian(x_num, axis=0)
        self.med = np.where(np.isfinite(self.med), self.med, 0.0)
        x_imp = np.where(np.isfinite(x_num), x_num, self.med)
        self.mu = x_imp.mean(axis=0)
        self.sd = x_imp.std(axis=0)
        self.sd = np.where(self.sd > 1e-7, self.sd, 1.0)
        self.cat_levels = {}
        for c in self.cat_cols:
            vals = df_tr[c].astype(str).fillna("(missing)")
            vc = vals.value_counts()
            # Keep levels appearing >= 10 times in training fold to prevent noisy ultra-rare dummies
            self.cat_levels[c] = sorted(vc.index[vc >= 10].tolist())

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        x_num = df[self.num_cols].to_numpy(dtype=np.float64)
        x_imp = np.where(np.isfinite(x_num), x_num, self.med)
        parts = [((x_imp - self.mu) / self.sd).astype(np.float32)]
        for c in self.cat_cols:
            vals = df[c].astype(str).fillna("(missing)").to_numpy()
            lvls = self.cat_levels[c]
            if not lvls:
                continue
            oh = np.zeros((len(df), len(lvls)), dtype=np.float32)
            idx_map = {v: i for i, v in enumerate(lvls)}
            for r, v in enumerate(vals):
                j = idx_map.get(v)
                if j is not None:
                    oh[r, j] = 1.0
            parts.append(oh)
        return np.hstack(parts)


def build_aef_probe_matrix(df: pd.DataFrame, stats_dict=None):
    """Builds 206-D pure 10-m AlphaEarth feature matrix: e_10m (64), e_150m (64), e_10m-e_150m (64), geom (14)."""
    e10 = df[AEF_10M].to_numpy(dtype=np.float64)
    e150 = df[AEF_150M].to_numpy(dtype=np.float64)
    diff = e10 - e150
    geom = df[AEF_GEOM].to_numpy(dtype=np.float64)
    X = np.hstack([e10, e150, diff, geom])
    if stats_dict is None:
        med = np.nanmedian(X, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xi = np.where(np.isfinite(X), X, med)
        mu = Xi.mean(axis=0)
        sd = Xi.std(axis=0)
        sd = np.where(sd > 1e-7, sd, 1.0)
        Z = ((Xi - mu) / sd).astype(np.float32)
        return Z, {"med": med, "mu": mu, "sd": sd}
    med, mu, sd = stats_dict["med"], stats_dict["mu"], stats_dict["sd"]
    Xi = np.where(np.isfinite(X), X, med)
    Z = ((Xi - mu) / sd).astype(np.float32)
    assert np.isfinite(Z).all() and float(np.max(np.abs(Z))) < 100.0, f"Unexpected scale in AEF probe: max={np.max(np.abs(Z))}"
    return Z


# ---------------------------------------------------------------------------
# Dual-Objective Study-Deconfounded Ridge (Gram-Cached Closed-Form Cholesky)
# ---------------------------------------------------------------------------
def _gram_blocks(X: np.ndarray, y: np.ndarray, groups: np.ndarray):
    X64 = X.astype(np.float64)
    y64 = y.astype(np.float64)
    xm = X64.mean(axis=0)
    ym = float(y64.mean())
    Xc = X64 - xm
    yc = y64 - ym
    XpXp = Xc.T @ Xc
    Xpyp = Xc.T @ yc
    Xw = center_by_group(X64, groups)
    yw = center_by_group(y64, groups)
    XwXw = Xw.T @ Xw
    Xwyw = Xw.T @ yw
    return xm, ym, XpXp, Xpyp, XwXw, Xwyw


def _solve_from_gram(xm, ym, XpXp, Xpyp, XwXw, Xwyw, alpha: float, lam_w: float):
    A = XpXp + lam_w * XwXw
    A.flat[:: A.shape[0] + 1] += alpha
    b = Xpyp + lam_w * Xwyw
    beta = linalg.solve(A, b, assume_a="pos", check_finite=False)
    b0 = ym - float(xm @ beta)
    return b0, beta


def cv_dual_ridge(X_tr, y_tr, g_tr, X_va, alphas=(10.0, 50.0, 250.0, 1200.0, 5000.0, 20000.0), lams=(0.0, 1.0, 3.0, 8.0)):
    gkf = list(GroupKFold(5).split(X_tr, groups=g_tr))
    # Precompute inner-fold Gram matrices ONCE (15x speedup!)
    fold_grams = []
    for tr_i, va_i in gkf:
        fold_grams.append((va_i, X_tr[va_i].astype(np.float64), _gram_blocks(X_tr[tr_i], y_tr[tr_i], g_tr[tr_i])))

    wy_tr = center_by_group(y_tr, g_tr)
    var_p = max(float(np.var(y_tr)), 1e-8)
    var_w = max(float(np.var(wy_tr)), 1e-8)

    best_score = np.inf
    best_cfg = (250.0, 1.0)
    best_oof = None
    for alpha in alphas:
        for lam in lams:
            oof = np.empty(len(y_tr), dtype=np.float64)
            for va_i, Xv, gb in fold_grams:
                b0, beta = _solve_from_gram(*gb, alpha, lam)
                oof[va_i] = b0 + Xv @ beta
            err = y_tr - oof
            werr = center_by_group(err, g_tr)
            score = (np.mean(err ** 2) / var_p) + 1.5 * (np.mean(werr ** 2) / var_w)
            if score < best_score:
                best_score = score
                best_cfg = (alpha, lam)
                best_oof = oof

    full_gb = _gram_blocks(X_tr, y_tr, g_tr)
    b0, beta = _solve_from_gram(*full_gb, best_cfg[0], best_cfg[1])
    pred_va = b0 + X_va.astype(np.float64) @ beta
    return pred_va, best_oof, best_cfg


# ---------------------------------------------------------------------------
# PyTorch NVIDIA GB10 GPU Theory-Factorized Multi-Scale NeuralCHANS
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.30):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + 0.5 * self.net(x)


class FactorizedNeuralCHANS(nn.Module):
    """
    Theory-Factorized 3-Branch Neural CHANS Distillation Network with Residual Linear Skips:
      y_hat = b0 + Phi_pool(macro) + Psi_10m(micro_10m, gate(macro_1km)) - Omega_chans(lu_chans)
    """
    def __init__(self, d_pool: int, d_micro: int, d_chans: int, d_gate: int, hidden: int = 128, dropout: float = 0.35):
        super().__init__()
        self.b0 = nn.Parameter(torch.zeros(1))
        self.pool_lin = nn.Linear(d_pool, 1, bias=False)
        self.pool_net = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(d_pool, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.micro_lin = nn.Linear(d_micro, 1, bias=False)
        self.micro_in = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(d_micro, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.micro_res = ResBlock(hidden, dropout=dropout)
        self.macro_gate = nn.Sequential(
            nn.Linear(d_gate, hidden),
            nn.Sigmoid(),
        )
        self.micro_out = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.chans_lin = nn.Linear(d_chans, 1, bias=False)
        self.chans_net = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(d_chans, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            ResBlock(64, dropout=dropout * 0.8),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.alpha_pool = nn.Parameter(torch.tensor(0.25))
        self.alpha_micro = nn.Parameter(torch.tensor(0.25))
        self.alpha_chans = nn.Parameter(torch.tensor(0.25))

    def forward(self, x_pool, x_micro, x_chans, x_gate):
        phi = self.pool_lin(x_pool).squeeze(-1) + self.alpha_pool * self.pool_net(x_pool).squeeze(-1)
        h_m = self.micro_res(self.micro_in(x_micro))
        g_m = self.macro_gate(x_gate)
        psi = self.micro_lin(x_micro).squeeze(-1) + self.alpha_micro * self.micro_out(h_m * (0.5 + g_m)).squeeze(-1)
        omega = self.chans_lin(x_chans).squeeze(-1) + self.alpha_chans * self.chans_net(x_chans).squeeze(-1)
        yhat = self.b0 + phi + psi - omega
        return yhat, phi, psi, omega


class RSOnlyMicroFoundationNet(nn.Module):
    """Remote-sensing-only 10-m + 1-km multi-scale neural network with linear skip (zero field LU)."""
    def __init__(self, d_1km: int, d_micro: int, hidden: int = 128, dropout: float = 0.35):
        super().__init__()
        self.b0 = nn.Parameter(torch.zeros(1))
        self.macro_lin = nn.Linear(d_1km, 1, bias=False)
        self.macro_net = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(d_1km, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.micro_lin = nn.Linear(d_micro, 1, bias=False)
        self.micro_in = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(d_micro, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.micro_res = ResBlock(hidden, dropout=dropout)
        self.gate = nn.Sequential(nn.Linear(d_1km, hidden), nn.Sigmoid())
        self.micro_out = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.alpha_nl = nn.Parameter(torch.tensor(0.25))

    def forward(self, x_1km, x_micro):
        phi = self.macro_lin(x_1km).squeeze(-1) + self.alpha_nl * self.macro_net(x_1km).squeeze(-1)
        h = self.micro_res(self.micro_in(x_micro))
        psi = self.micro_lin(x_micro).squeeze(-1) + self.alpha_nl * self.micro_out(h * (0.5 + self.gate(x_1km))).squeeze(-1)
        return self.b0 + phi + psi, phi, psi


def study_grouped_loss(yhat, y, study_ids, var_pool, var_within, phi=None, rank_weight=0.25, within_weight=1.5):
    """Fully vectorized GPU study-centered MSE + within-study pairwise ranking loss (zero Python loops!)."""
    mse_pool = torch.mean((yhat - y) ** 2) / max(var_pool, 1e-6)

    uniq, inv = torch.unique(study_ids, return_inverse=True)
    n_st = uniq.shape[0]
    counts = torch.bincount(inv, minlength=n_st).float().clamp(min=1.0)
    y_mean = torch.zeros(n_st, device=y.device).scatter_add_(0, inv, y) / counts
    p_mean = torch.zeros(n_st, device=y.device).scatter_add_(0, inv, yhat) / counts
    yw = y - y_mean[inv]
    pw = yhat - p_mean[inv]
    mse_within = torch.mean((pw - yw) ** 2) / max(var_within, 1e-6)

    aux_pool = 0.0
    if phi is not None:
        phi_mean = torch.zeros(n_st, device=y.device).scatter_add_(0, inv, phi) / counts
        aux_pool = 0.20 * torch.mean((phi_mean - y_mean) ** 2) / max(var_pool, 1e-6)

    # Fully vectorized pairwise margin ranking on up to 512 batch sites on GPU
    B = y.shape[0]
    if B > 512:
        idx_r = torch.randperm(B, device=y.device)[:512]
        yr, pr, gr = y[idx_r], yhat[idx_r], inv[idx_r]
    else:
        yr, pr, gr = y, yhat, inv
    same_st = gr.unsqueeze(1) == gr.unsqueeze(0)
    dy = yr.unsqueeze(1) - yr.unsqueeze(0)
    dp = pr.unsqueeze(1) - pr.unsqueeze(0)
    mask = same_st & (dy > 1e-6)
    if mask.any():
        w_pair = dy[mask].clamp(max=2.0)
        rank_loss = torch.sum(w_pair * F.softplus(-3.0 * dp[mask])) / (torch.sum(w_pair) + 1e-6)
    else:
        rank_loss = torch.tensor(0.0, device=y.device)

    return mse_pool + within_weight * mse_within + rank_weight * rank_loss + aux_pool


def train_gpu_factorized_ensemble(
    Xp_tr, Xm_tr, Xc_tr, Xg_tr, y_tr, g_tr,
    Xp_va, Xm_va, Xc_va, Xg_va,
    seeds=(101, 202, 303), epochs=55, lr=1.2e-3, wd=4.0e-2, batch_studies=24,
):
    """
    Trains 3-seed study-grouped GPU FactorizedNeuralCHANS with inner study-CV early stopping.
    Returns (test_preds, test_phi, test_psi, test_omega, inner_oof_preds).
    """
    # Map study strings to integer ids
    _, g_int = np.unique(g_tr, return_inverse=True)
    gkf = list(GroupKFold(5).split(Xp_tr, groups=g_tr))

    # Move full fold tensors once onto GB10 GPU (<40 MB VRAM!)
    t_Xp = torch.tensor(Xp_tr, dtype=torch.float32, device=DEVICE)
    t_Xm = torch.tensor(Xm_tr, dtype=torch.float32, device=DEVICE)
    t_Xc = torch.tensor(Xc_tr, dtype=torch.float32, device=DEVICE)
    t_Xg = torch.tensor(Xg_tr, dtype=torch.float32, device=DEVICE)
    t_y = torch.tensor(y_tr, dtype=torch.float32, device=DEVICE)
    t_g = torch.tensor(g_int, dtype=torch.long, device=DEVICE)

    v_Xp = torch.tensor(Xp_va, dtype=torch.float32, device=DEVICE)
    v_Xm = torch.tensor(Xm_va, dtype=torch.float32, device=DEVICE)
    v_Xc = torch.tensor(Xc_va, dtype=torch.float32, device=DEVICE)
    v_Xg = torch.tensor(Xg_va, dtype=torch.float32, device=DEVICE)

    def _fit_one(tr_idx, es_idx, seed):
        set_seed(seed)
        model = FactorizedNeuralCHANS(
            Xp_tr.shape[1], Xm_tr.shape[1], Xc_tr.shape[1], Xg_tr.shape[1],
            hidden=128, dropout=0.30,
        ).to(DEVICE)
        # Initialize bias to training mean
        with torch.no_grad():
            model.b0.fill_(float(y_tr[tr_idx].mean()))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        y_sub = y_tr[tr_idx]
        var_p = float(np.var(y_sub))
        var_w = float(np.var(center_by_group(y_sub, g_tr[tr_idx])))

        # Pre-index site indices per training study for exact study-grouped mini-batches
        tr_studies = np.unique(g_int[tr_idx])
        st_to_sites = {int(s): torch.tensor(tr_idx[g_int[tr_idx] == s], dtype=torch.long, device=DEVICE) for s in tr_studies}

        es_t = torch.tensor(es_idx, dtype=torch.long, device=DEVICE)
        es_y = y_tr[es_idx]
        es_g = g_tr[es_idx]
        es_vp = max(float(np.var(es_y)), 1e-8)
        es_vw = max(float(np.var(center_by_group(es_y, es_g))), 1e-8)

        best_loss = np.inf
        best_state = None
        patience = 12
        wait = 0
        rng = np.random.default_rng(seed)

        for ep in range(epochs):
            model.train()
            perm_st = rng.permutation(tr_studies)
            for b0 in range(0, len(perm_st), batch_studies):
                b_st = perm_st[b0 : b0 + batch_studies]
                b_idx = torch.cat([st_to_sites[int(s)] for s in b_st])
                opt.zero_grad(set_to_none=True)
                yhat, phi, _, _ = model(t_Xp[b_idx], t_Xm[b_idx], t_Xc[b_idx], t_Xg[b_idx])
                loss = study_grouped_loss(yhat, t_y[b_idx], t_g[b_idx], var_p, var_w, phi=phi)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                p_es, _, _, _ = model(t_Xp[es_t], t_Xm[es_t], t_Xc[es_t], t_Xg[es_t])
                p_np = p_es.cpu().numpy()
                err = es_y - p_np
                werr = center_by_group(err, es_g)
                val_loss = float(np.mean(err ** 2) / es_vp + 1.5 * np.mean(werr ** 2) / es_vw)
            if val_loss < best_loss - 1e-5:
                best_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        model.eval()
        return model

    # 5-fold inner CV produces exact leak-free inner OOF AND 5-fold x 1-seed + extra seeds ensemble for test!
    inner_oof = np.zeros(len(y_tr), dtype=np.float64)
    test_preds, test_phi, test_psi, test_omega = [], [], [], []
    for k, (tr_i, es_i) in enumerate(gkf):
        m = _fit_one(tr_i, es_i, seed=seeds[k % len(seeds)] + k * 17)
        with torch.no_grad():
            es_t = torch.tensor(es_i, dtype=torch.long, device=DEVICE)
            p_es, _, _, _ = m(t_Xp[es_t], t_Xm[es_t], t_Xc[es_t], t_Xg[es_t])
            inner_oof[es_i] = p_es.cpu().numpy()
            pv, phi_v, psi_v, om_v = m(v_Xp, v_Xm, v_Xc, v_Xg)
            b0_val = float(m.b0.item())
            test_preds.append(pv.cpu().numpy())
            test_phi.append(phi_v.cpu().numpy() + b0_val)
            test_psi.append(psi_v.cpu().numpy())
            test_omega.append(om_v.cpu().numpy())
        del m
    torch.cuda.empty_cache()
    return (
        np.mean(test_preds, axis=0),
        np.mean(test_phi, axis=0),
        np.mean(test_psi, axis=0),
        np.mean(test_omega, axis=0),
        inner_oof,
    )


def train_gpu_rsonly_ensemble(X1_tr, Xm_tr, y_tr, g_tr, X1_va, Xm_va, seeds=(401, 502, 603), epochs=50):
    _, g_int = np.unique(g_tr, return_inverse=True)
    gkf = list(GroupKFold(5).split(X1_tr, groups=g_tr))

    t_X1 = torch.tensor(X1_tr, dtype=torch.float32, device=DEVICE)
    t_Xm = torch.tensor(Xm_tr, dtype=torch.float32, device=DEVICE)
    t_y = torch.tensor(y_tr, dtype=torch.float32, device=DEVICE)
    t_g = torch.tensor(g_int, dtype=torch.long, device=DEVICE)
    v_X1 = torch.tensor(X1_va, dtype=torch.float32, device=DEVICE)
    v_Xm = torch.tensor(Xm_va, dtype=torch.float32, device=DEVICE)

    inner_oof = np.zeros(len(y_tr), dtype=np.float64)
    test_preds = []
    for k, (tr_i, es_i) in enumerate(gkf):
        seed = seeds[k % len(seeds)] + k * 13
        set_seed(seed)
        model = RSOnlyMicroFoundationNet(X1_tr.shape[1], Xm_tr.shape[1], hidden=128, dropout=0.30).to(DEVICE)
        with torch.no_grad():
            model.b0.fill_(float(y_tr[tr_i].mean()))
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=4.0e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        y_sub = y_tr[tr_i]
        var_p = float(np.var(y_sub))
        var_w = float(np.var(center_by_group(y_sub, g_tr[tr_i])))
        tr_studies = np.unique(g_int[tr_i])
        st_to_sites = {int(s): torch.tensor(tr_i[g_int[tr_i] == s], dtype=torch.long, device=DEVICE) for s in tr_studies}
        es_t = torch.tensor(es_i, dtype=torch.long, device=DEVICE)
        es_y, es_g = y_tr[es_i], g_tr[es_i]
        es_vp = max(float(np.var(es_y)), 1e-8)
        es_vw = max(float(np.var(center_by_group(es_y, es_g))), 1e-8)

        best_loss, best_state, wait = np.inf, None, 0
        rng = np.random.default_rng(seed)
        for ep in range(epochs):
            model.train()
            perm_st = rng.permutation(tr_studies)
            for b0 in range(0, len(perm_st), 24):
                b_idx = torch.cat([st_to_sites[int(s)] for s in perm_st[b0 : b0 + 24]])
                opt.zero_grad(set_to_none=True)
                yhat, phi, _ = model(t_X1[b_idx], t_Xm[b_idx])
                loss = study_grouped_loss(yhat, t_y[b_idx], t_g[b_idx], var_p, var_w, phi=phi)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                p_np = model(t_X1[es_t], t_Xm[es_t])[0].cpu().numpy()
                err = es_y - p_np
                werr = center_by_group(err, es_g)
                vl = float(np.mean(err ** 2) / es_vp + 1.5 * np.mean(werr ** 2) / es_vw)
            if vl < best_loss - 1e-5:
                best_loss = vl
                best_state = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= 10:
                    break
        model.load_state_dict({kk: vv.to(DEVICE) for kk, vv in best_state.items()})
        model.eval()
        with torch.no_grad():
            inner_oof[es_i] = model(t_X1[es_t], t_Xm[es_t])[0].cpu().numpy()
            test_preds.append(model(v_X1, v_Xm)[0].cpu().numpy())
        del model
    torch.cuda.empty_cache()
    return np.mean(test_preds, axis=0), inner_oof


# ---------------------------------------------------------------------------
# Fast Regularized LightGBM (Inner Study-Grouped Early Stopping)
# ---------------------------------------------------------------------------
def fit_lgbm_study_cv(X_tr, y_tr, g_tr, X_va, num_leaves=23, min_child=80, reg_lambda=10.0, n_jobs=12):
    gkf = list(GroupKFold(5).split(X_tr, groups=g_tr))
    oof = np.zeros(len(y_tr), dtype=np.float64)
    preds = []
    for k, (tr_i, es_i) in enumerate(gkf):
        model = lgb.LGBMRegressor(
            n_estimators=500, learning_rate=0.03, num_leaves=num_leaves,
            max_depth=5, min_child_samples=min_child, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.6, reg_alpha=2.0, reg_lambda=reg_lambda,
            random_state=42 + k, deterministic=True, force_col_wise=True,
            n_jobs=n_jobs, verbosity=-1,
        )
        model.fit(
            X_tr[tr_i], y_tr[tr_i],
            eval_set=[(X_tr[es_i], y_tr[es_i])],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        oof[es_i] = model.predict(X_tr[es_i])
        preds.append(model.predict(X_va))
    return np.mean(preds, axis=0), oof


# ---------------------------------------------------------------------------
# Nested Non-Negative Hybrid Distillation Fusion (Zero Leakage!)
# ---------------------------------------------------------------------------
def fit_nnls_fusion(X_oof, y_tr, g_tr, X_va):
    """Selects optimal composite pooled+within NNLS weights strictly via inner study CV."""
    gkf = list(GroupKFold(5).split(X_oof, groups=g_tr))
    best_lam, best_loss = 1.0, np.inf
    for lam in (0.0, 0.5, 1.5, 3.0):
        tot = 0.0
        for tr_i, va_i in gkf:
            b0, w = _solve_nnls(X_oof[tr_i], y_tr[tr_i], g_tr[tr_i], lam)
            pred = b0 + X_oof[va_i] @ w
            err = y_tr[va_i] - pred
            werr = center_by_group(err, g_tr[va_i])
            wy = center_by_group(y_tr[va_i], g_tr[va_i])
            tot += np.mean(err ** 2) / max(np.var(y_tr[va_i]), 1e-8) + 1.5 * np.mean(werr ** 2) / max(np.var(wy), 1e-8)
        if tot < best_loss:
            best_loss = tot
            best_lam = lam
    b0, w = _solve_nnls(X_oof, y_tr, g_tr, best_lam)
    return b0 + X_va @ w, b0, w, best_lam


def _solve_nnls(X, y, g, lam):
    mu = X.mean(axis=0)
    ym = y.mean()
    Xc = X - mu
    yc = y - ym
    if lam > 0:
        Xw = center_by_group(X, g)
        yw = center_by_group(y, g)
        des = np.vstack([Xc, np.sqrt(lam) * Xw])
        tgt = np.r_[yc, np.sqrt(lam) * yw]
    else:
        des, tgt = Xc, yc
    sc = np.maximum(X.std(axis=0), 1e-6)
    des = np.vstack([des, np.diag(sc * np.sqrt(0.002 * len(y)))])
    tgt = np.r_[tgt, np.zeros(X.shape[1])]
    w = optimize.nnls(des, tgt)[0]
    b0 = ym - float(mu @ w)
    return b0, w


# ---------------------------------------------------------------------------
# Part B: Run All Phase 2 Models Under Exact Frozen Phase 1 Outer Folds
# ---------------------------------------------------------------------------
def build_micro_tensor(df_tr, df_va):
    """Builds 245-D micro-habitat tensor: e10(64), e150(64), e10-e150(64), geom(14), struct(39)."""
    def _raw(df):
        e10 = df[AEF_10M].to_numpy(dtype=np.float64)
        e150 = df[AEF_150M].to_numpy(dtype=np.float64)
        diff = e10 - e150
        geom = df[AEF_GEOM].to_numpy(dtype=np.float64)
        st = df[STRUCT_10M].to_numpy(dtype=np.float64)
        return np.hstack([e10, e150, diff, geom, st])

    Xtr = _raw(df_tr)
    Xva = _raw(df_va)
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, med)
    Xva = np.where(np.isfinite(Xva), Xva, med)
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd = np.where(sd > 1e-7, sd, 1.0)
    return ((Xtr - mu) / sd).astype(np.float32), ((Xva - mu) / sd).astype(np.float32)


def run_regime_benchmark(reg_name: str, q: pd.DataFrame, p1_oof: pd.DataFrame, full_lu: bool):
    print(f"\n================ RUNNING PHASE 2 REGIME: {reg_name} (n={len(q)}, studies={q['SS'].nunique()}) ================", flush=True)
    # Align exact fold and Phase 1 frozen predictions 1:1 on SSBS
    p1 = p1_oof.set_index("SSBS").loc[q["SSBS"].to_numpy()].reset_index()
    assert np.array_equal(p1["SSBS"].to_numpy(), q["SSBS"].to_numpy())
    assert np.array_equal(p1["SS"].to_numpy(), q["SS"].to_numpy())
    for tar in TARGETS:
        assert np.allclose(p1[tar].to_numpy(), q[tar].to_numpy(), atol=1e-11, rtol=0.0), f"Target mismatch {tar}"

    folds_arr = p1["fold"].to_numpy(dtype=int)
    out_df = p1.copy()

    new_models = [
        "P2_M1_10m_PhysStruct_CHANS",
        "P2_M2_10m_AlphaEarth_LinearProbe",
        "P2_M3_10m_Full_GBDT",
        "P2_M4_10m_GPU_RSOnly_Neural",
        "P2_M4_10m_GPU_Factorized_NeuralCHANS",
        "P2_M5_10m_Hybrid_Distillation",
    ]
    for tar in TARGETS:
        for m in new_models:
            out_df[f"{tar}__{m}"] = np.nan
        for comp in ("Neural_Phi_pool", "Neural_Psi_10m", "Neural_Omega_chans"):
            out_df[f"{tar}__{comp}"] = np.nan

    fold_audit = {}
    for f in range(1, 6):
        t_f = time.time()
        tr_mask = folds_arr != f
        va_mask = folds_arr == f
        tr = q.iloc[tr_mask].reset_index(drop=True)
        va = q.iloc[va_mask].reset_index(drop=True)
        # Hard leak-proof check: zero study overlap between train and test fold!
        assert len(set(tr["SS"]).intersection(set(va["SS"]))) == 0, f"Study overlap in fold {f}!"
        g_tr = tr["SS"].to_numpy()

        # Precompute target-independent fold-internal feature matrices
        X_aef_tr, aef_stats = build_aef_probe_matrix(tr)
        X_aef_va = build_aef_probe_matrix(va, aef_stats)
        X_micro_tr, X_micro_va = build_micro_tensor(tr, va)

        # 1-km macro gate & RS-only 1-km matrix
        enc_1km = FoldEncoder(tr, RAW_1KM + KERN_1KM)
        X_1km_tr, X_1km_va = enc_1km.transform(tr), enc_1km.transform(va)

        # Fold-internal PCA of 10-m AlphaEarth & 10m-150m edge contrast for GBDT (zero leakage!)
        pca_10 = PCA(n_components=24, random_state=42).fit(X_aef_tr[:, :64])
        pca_diff = PCA(n_components=12, random_state=42).fit(X_aef_tr[:, 128:192])
        Z_pca_tr = np.hstack([pca_10.transform(X_aef_tr[:, :64]), pca_diff.transform(X_aef_tr[:, 128:192])]).astype(np.float32)
        Z_pca_va = np.hstack([pca_10.transform(X_aef_va[:, :64]), pca_diff.transform(X_aef_va[:, 128:192])]).astype(np.float32)

        fold_audit[f"fold_{f}"] = {}
        for j, tar in enumerate(TARGETS):
            protocol = (j == 2)  # Exact Phase 1 protocol convention!
            y_tr = tr[tar].to_numpy(dtype=np.float64)

            # Covariate blocks aligned with Phase 1
            pool_num = ENV[2:] + RAW_1KM + KERN_1KM + (PROTO if protocol else [])
            pool_cat = ["Biome", "Realm", "Study_common_taxon"] + (PROTO_CAT if protocol else [])
            chans_num = LU + CHANS_1KM + ["Tropical_flag"] + ["H_nat_10km", "H_crop_10km", "percolation_giant_25km", "wc_nat_150m", "wc_crop_150m"]
            chans_cat = (LANDCAT + ["unrepresented_LU"]) if full_lu else []

            enc_pool = FoldEncoder(tr, pool_num, pool_cat)
            Xp_tr, Xp_va = enc_pool.transform(tr), enc_pool.transform(va)

            enc_chans = FoldEncoder(tr, chans_num, chans_cat)
            Xc_tr, Xc_va = enc_chans.transform(tr), enc_chans.transform(va)

            # 1) P2_M1: 1-km B5 features + 10-m Physical Structure (WorldCover + Canopy, NO AlphaEarth)
            m1_num = list(dict.fromkeys(LU + ENV + RAW_1KM + KERN_1KM + CHANS_1KM + ["Tropical_flag"] + STRUCT_10M + (PROTO if protocol else [])))
            m1_cat = CTX + (LANDCAT + ["unrepresented_LU"] if full_lu else []) + (PROTO_CAT if protocol else [])
            enc_m1 = FoldEncoder(tr, m1_num, m1_cat)
            Xm1_tr, Xm1_va = enc_m1.transform(tr), enc_m1.transform(va)
            p_m1_r, oof_m1_r, cfg_m1 = cv_dual_ridge(Xm1_tr, y_tr, g_tr, Xm1_va)
            p_m1_g, oof_m1_g = fit_lgbm_study_cv(Xm1_tr, y_tr, g_tr, Xm1_va, num_leaves=15, min_child=80, reg_lambda=10.0)
            p_m1, _, w_m1, _ = fit_nnls_fusion(np.column_stack([oof_m1_r, oof_m1_g]), y_tr, g_tr, np.column_stack([p_m1_r, p_m1_g]))

            # 2) P2_M2: Pure 10-m AlphaEarth Linear Probe (ZERO LU/climate/1km)
            p_m2, oof_m2, cfg_m2 = cv_dual_ridge(X_aef_tr, y_tr, g_tr, X_aef_va)

            # 3) P2_M3: Full 1-km + 10-m Struct + 10-m AlphaEarth PCA/Geom Regularized GBDT
            Xm3_tr = np.hstack([Xm1_tr, X_aef_tr[:, 192:], Z_pca_tr])
            Xm3_va = np.hstack([Xm1_va, X_aef_va[:, 192:], Z_pca_va])
            p_m3, oof_m3 = fit_lgbm_study_cv(Xm3_tr, y_tr, g_tr, Xm3_va, num_leaves=23, min_child=80, reg_lambda=12.0)

            # 4) P2_M4_RSOnly: Pure Remote Sensing (10-m AlphaEarth+Canopy+WC + 1-km EarthEnv) GPU Neural
            p_m4_rs, oof_m4_rs = train_gpu_rsonly_ensemble(X_1km_tr, X_micro_tr, y_tr, g_tr, X_1km_va, X_micro_va)

            # 5) P2_M4_Full: GB10 GPU Theory-Factorized Multi-Scale NeuralCHANS
            p_m4, phi_va, psi_va, om_va, oof_m4 = train_gpu_factorized_ensemble(
                Xp_tr, X_micro_tr, Xc_tr, X_1km_tr, y_tr, g_tr,
                Xp_va, X_micro_va, Xc_va, X_1km_va,
            )
            # Exact additive reconstruction assertion!
            assert np.allclose(p_m4, phi_va + psi_va - om_va, atol=1e-4), "NeuralCHANS factor reconstruction error!"

            # 6) P2_M5: Strictly Nested Leak-Free Hybrid Distillation
            # Also include a pure 1-km study-deconfounded Ridge teacher inside inner CV so M5 strictly nests 1-km + 10-m!
            enc_1km_chans = FoldEncoder(
                tr,
                list(dict.fromkeys(LU + ENV + RAW_1KM + KERN_1KM + CHANS_1KM + ["Tropical_flag"] + (PROTO if protocol else []))),
                m1_cat,
            )
            p_1km_r, oof_1km_r, _ = cv_dual_ridge(enc_1km_chans.transform(tr), y_tr, g_tr, enc_1km_chans.transform(va))

            stack_oof = np.column_stack([oof_1km_r, oof_m1_r, oof_m1_g, oof_m2, oof_m3, oof_m4_rs, oof_m4])
            stack_va = np.column_stack([p_1km_r, p_m1_r, p_m1_g, p_m2, p_m3, p_m4_rs, p_m4])
            p_m5, b0_m5, w_m5, lam_m5 = fit_nnls_fusion(stack_oof, y_tr, g_tr, stack_va)

            out_df.loc[va_mask, f"{tar}__P2_M1_10m_PhysStruct_CHANS"] = p_m1
            out_df.loc[va_mask, f"{tar}__P2_M2_10m_AlphaEarth_LinearProbe"] = p_m2
            out_df.loc[va_mask, f"{tar}__P2_M3_10m_Full_GBDT"] = p_m3
            out_df.loc[va_mask, f"{tar}__P2_M4_10m_GPU_RSOnly_Neural"] = p_m4_rs
            out_df.loc[va_mask, f"{tar}__P2_M4_10m_GPU_Factorized_NeuralCHANS"] = p_m4
            out_df.loc[va_mask, f"{tar}__P2_M5_10m_Hybrid_Distillation"] = p_m5
            out_df.loc[va_mask, f"{tar}__Neural_Phi_pool"] = phi_va
            out_df.loc[va_mask, f"{tar}__Neural_Psi_10m"] = psi_va
            out_df.loc[va_mask, f"{tar}__Neural_Omega_chans"] = om_va

            fold_audit[f"fold_{f}"][tar] = {
                "m1_ridge_cfg": list(cfg_m1),
                "m2_aef_cfg": list(cfg_m2),
                "m5_nnls_lam": float(lam_m5),
                "m5_nnls_weights": [round(float(x), 5) for x in w_m5],
                "m5_components": ["1km_ridge", "10m_struct_ridge", "10m_struct_gbdt", "10m_aef_probe", "10m_full_gbdt", "10m_gpu_rsonly", "10m_gpu_neuralchans"],
            }
        print(f"  [{reg_name}] Fold {f}/5 completed in {time.time() - t_f:.1f}s", flush=True)
        gc.collect()

    # Assert zero NaNs in all predictions
    for tar in TARGETS:
        for m in new_models:
            assert out_df[f"{tar}__{m}"].notna().all(), f"NaN in {tar}__{m}!"
    out_path = OUT_DIR / f"oof_phase2_{reg_name}.parquet"
    out_df.to_parquet(out_path, index=False)
    return out_df, fold_audit


# ---------------------------------------------------------------------------
# Part C: 10-m vs 1-km Percolation & Tropical Cropland Reversal
# ---------------------------------------------------------------------------
def run_10m_percolation_and_reversal(d: pd.DataFrame):
    rows = []
    # Compare 1-km H_nat_10km vs 10-m wc_nat_150m & wc_nat_500m & canopy_mean_150m threshold scans
    h_grid = np.round(np.arange(0.10, 0.81, 0.05), 2)
    for var in ("H_nat_10km", "wc_nat_150m", "wc_nat_500m"):
        valid = d[[var, "SS", "Scaled_Species_richness", "Scaled_Geometric_mean_abundance", "log1p_Species_richness"]].dropna()
        x = valid[var].to_numpy(dtype=np.float64)
        ss = valid["SS"].to_numpy()
        for tar in TARGETS:
            y = valid[tar].to_numpy(dtype=np.float64)
            yw = center_by_group(y, ss)
            best_h, best_sse = None, np.inf
            best_slopes = (np.nan, np.nan)
            for h in h_grid:
                lo_t = np.minimum(x - h, 0.0)
                hi_t = np.maximum(x - h, 0.0)
                X = np.column_stack([center_by_group(lo_t, ss), center_by_group(hi_t, ss)])
                coef = np.linalg.lstsq(X, yw, rcond=None)[0]
                sse = float(np.sum((yw - X @ coef) ** 2))
                if sse < best_sse:
                    best_sse = sse
                    best_h = float(h)
                    best_slopes = (float(coef[0]), float(coef[1]))
            # Linear within-study baseline SSE
            xl = center_by_group(x, ss)
            bl = float((xl @ yw) / max(xl @ xl, 1e-12))
            lin_sse = float(np.sum((yw - bl * xl) ** 2))
            rows.append(dict(
                habitat_metric=var, target=tar, n_sites=len(valid),
                best_H_star=best_h, slope_below=best_slopes[0], slope_above=best_slopes[1],
                slope_ratio_below_vs_above=best_slopes[0] / best_slopes[1] if abs(best_slopes[1]) > 1e-6 else np.nan,
                within_R2_linear=1.0 - lin_sse / float(yw @ yw),
                within_R2_hinge=1.0 - best_sse / float(yw @ yw),
            ))
    df_perc = pd.DataFrame(rows)
    df_perc.to_csv(OUT_DIR / "phase2_percolation_10m_vs_1km.csv", index=False)

    # Also test within-study correlation of 10-m canopy height & 10-m naturalness vs 1-km naturalness
    diag = {}
    for col in ("H_nat_1km", "H_nat_10km", "wc_nat_50m", "wc_nat_150m", "wc_nat_500m", "canopy_10m", "canopy_mean_150m", "canopy_std_150m", "aef_disp_150m", "aef_cos_150m", "wc_shannon_150m"):
        sub = d[[col, "SS", *TARGETS]].dropna()
        xw = center_by_group(sub[col].to_numpy(dtype=np.float64), sub["SS"].to_numpy())
        diag[col] = {}
        for tar in TARGETS:
            yw = center_by_group(sub[tar].to_numpy(dtype=np.float64), sub["SS"].to_numpy())
            r = float(np.corrcoef(xw, yw)[0, 1]) if np.std(xw) > 1e-9 else np.nan
            diag[col][tar] = round(r, 5)
    (OUT_DIR / "phase2_10m_within_study_correlations.json").write_text(json.dumps(diag, indent=2))
    print("\n=== PART C: 10-m vs 1-km WITHIN-STUDY CORRELATIONS ===")
    print(pd.DataFrame(diag).T.to_string(), flush=True)
    return df_perc, diag


# ---------------------------------------------------------------------------
# Part D: Strict Zero-Shot Cross-Database Transfer (PREDICTS -> BioTIME 2.0)
# ---------------------------------------------------------------------------
def run_biotime2_zeroshot(d_pred: pd.DataFrame):
    print("\n================ PART D: ZERO-SHOT TRANSFER (PREDICTS -> BioTIME 2.0) ================", flush=True)
    bt_coh = pd.read_parquet(IN_DIR / "biotime2_external_cohort.parquet")
    bt_10m = pd.read_parquet(IN_DIR / "biotime2_10m_embeddings_features.parquet")
    bt_1km = pd.read_parquet(IN_DIR / "biotime2_1km_earthenv_features.parquet")
    bt = bt_coh.merge(bt_10m, on="SSBS", validate="one_to_one").merge(bt_1km, on="SSBS", validate="one_to_one")
    bt = add_10m_indicators(bt)
    assert len(bt) == len(bt_coh) == 6443

    # Shared satellite-only feature matrices fit STRICTLY on all 31,097 PREDICTS sites (ZERO BioTIME peeking!)
    g_pred = d_pred["SS"].to_numpy()
    enc_1km = FoldEncoder(d_pred, SHARED_1KM_RS)
    X1_tr, X1_bt = enc_1km.transform(d_pred), enc_1km.transform(bt)

    enc_st = FoldEncoder(d_pred, STRUCT_10M)
    Xst_tr, Xst_bt = enc_st.transform(d_pred), enc_st.transform(bt)

    Xaef_tr, aef_stats = build_aef_probe_matrix(d_pred)
    Xaef_bt = build_aef_probe_matrix(bt, aef_stats)

    Xmic_tr, Xmic_bt = build_micro_tensor(d_pred, bt)

    zs_preds = bt[["SSBS", "SS", "TAXA", "CLIMATE", "Tropical_flag", "dist_to_predicts_km", *TARGETS]].copy()
    zs_preds["fold"] = 1

    zs_models = [
        "ZS_1km_EarthEnv_Ridge",
        "ZS_10m_PhysStruct_Ridge",
        "ZS_10m_AlphaEarth_Probe",
        "ZS_10m_GPU_MicroFoundationNet",
        "ZS_10m_Hybrid_RS_Distillation",
    ]

    for tar in TARGETS:
        y_tr = d_pred[tar].to_numpy(dtype=np.float64)
        p_1km, oof_1km, _ = cv_dual_ridge(X1_tr, y_tr, g_pred, X1_bt)
        p_st, oof_st, _ = cv_dual_ridge(Xst_tr, y_tr, g_pred, Xst_bt)
        p_aef, oof_aef, _ = cv_dual_ridge(Xaef_tr, y_tr, g_pred, Xaef_bt)
        p_gpu, oof_gpu = train_gpu_rsonly_ensemble(X1_tr, Xmic_tr, y_tr, g_pred, X1_bt, Xmic_bt)
        p_hyb, _, _, _ = fit_nnls_fusion(
            np.column_stack([oof_1km, oof_st, oof_aef, oof_gpu]),
            y_tr, g_pred,
            np.column_stack([p_1km, p_st, p_aef, p_gpu]),
        )
        zs_preds[f"{tar}__ZS_1km_EarthEnv_Ridge"] = p_1km
        zs_preds[f"{tar}__ZS_10m_PhysStruct_Ridge"] = p_st
        zs_preds[f"{tar}__ZS_10m_AlphaEarth_Probe"] = p_aef
        zs_preds[f"{tar}__ZS_10m_GPU_MicroFoundationNet"] = p_gpu
        zs_preds[f"{tar}__ZS_10m_Hybrid_RS_Distillation"] = p_hyb
        print(f"  Zero-shot trained & predicted {tar}", flush=True)

    zs_preds.to_parquet(OUT_DIR / "biotime2_zeroshot_predictions.parquet", index=False)

    # Evaluate on Full BioTIME 2.0 (6,443 / 107) AND Strict >10km Spatial Disjoint (5,982 / 102)
    rows = []
    paired_zs = []
    for scope_name, mask in [
        ("BioTIME2_Full", np.ones(len(zs_preds), dtype=bool)),
        ("BioTIME2_Strict_gt10km", zs_preds["dist_to_predicts_km"].to_numpy() > 10.0),
        ("BioTIME2_Tropical", zs_preds["Tropical_flag"].to_numpy() == 1.0),
        ("BioTIME2_NonTropical", zs_preds["Tropical_flag"].to_numpy() == 0.0),
    ]:
        sub_all = zs_preds.loc[mask].copy()
        for tar in TARGETS:
            sub = sub_all.dropna(subset=[tar]).copy()
            # Keep studies with >=2 sites and nonzero variance for that target
            st_ok = sub.groupby("SS")[tar].agg(["size", "std"])
            st_ok = st_ok[(st_ok["size"] >= 2) & (st_ok["std"] > 0)].index
            sub = sub[sub["SS"].isin(st_ok)].copy()
            st_scores = {}
            for m in zs_models:
                col = f"{tar}__{m}"
                s = study_scores(sub, tar, col)
                st_scores[m] = s
                meas = aggregate_measures(sub, s, tar, col)
                rows.append(dict(
                    scope=scope_name, target=tar, model=m,
                    n_sites=len(sub), n_studies=len(s), n_rho_studies=int(s["rho"].count()),
                    **meas,
                ))
            base_s = st_scores["ZS_1km_EarthEnv_Ridge"]
            for m in zs_models[1:]:
                for metric, delta, lo, hi, p in paired_study_test(st_scores[m], base_s):
                    paired_zs.append(dict(
                        scope=scope_name, target=tar, model=m,
                        comparator="ZS_1km_EarthEnv_Ridge", metric=metric,
                        model_minus_1km=delta, ci_low=lo, ci_high=hi, wilcoxon_p=p,
                        n_studies=len(base_s),
                    ))

    # Taxon breakdown on strict >10km log1p_Species_richness
    strat_rows = []
    sub_gt10 = zs_preds[zs_preds["dist_to_predicts_km"] > 10.0].copy()
    for taxon, df_t in sub_gt10.groupby("TAXA"):
        if df_t["SS"].nunique() < 3:
            continue
        for tar in ("Scaled_Species_richness", "log1p_Species_richness"):
            for m in ("ZS_1km_EarthEnv_Ridge", "ZS_10m_AlphaEarth_Probe", "ZS_10m_GPU_MicroFoundationNet", "ZS_10m_Hybrid_RS_Distillation"):
                col = f"{tar}__{m}"
                s = study_scores(df_t, tar, col)
                meas = aggregate_measures(df_t, s, tar, col)
                strat_rows.append(dict(taxon=taxon, target=tar, model=m, n_sites=len(df_t), n_studies=len(s), **meas))

    df_zs = pd.DataFrame(rows)
    df_zsp = pd.DataFrame(paired_zs)
    df_zst = pd.DataFrame(strat_rows)
    df_zs.to_csv(OUT_DIR / "biotime2_zeroshot_validation.csv", index=False)
    df_zsp.to_csv(OUT_DIR / "biotime2_zeroshot_paired_tests.csv", index=False)
    df_zst.to_csv(OUT_DIR / "biotime2_zeroshot_by_taxon.csv", index=False)

    print("\n=== ZERO-SHOT BioTIME 2.0 (Strict >10 km from PREDICTS) ===")
    view = df_zs[df_zs["scope"] == "BioTIME2_Strict_gt10km"][["target", "model", "pooled_R2", "within_study_R2", "within_study_rho_mean", "within_study_pair_concordance_halfcredit"]]
    print(view.to_string(index=False), flush=True)
    return df_zs, df_zsp


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    print(f"=== PHASE 2 LINE 10 GPU BENCHMARK | Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===", flush=True)
    d = load_predicts_master()

    p1_cross = pd.read_parquet(IN_DIR / "oof_predictions_CrossStudy_NEE2026.parquet")
    p1_spat = pd.read_parquet(IN_DIR / "oof_predictions_SpatialBlock_Full31k.parquet")

    # Align exact Phase 1 subsets
    q_cross = d.set_index("SSBS").loc[p1_cross["SSBS"].to_numpy()].reset_index()
    q_spat = d.set_index("SSBS").loc[p1_spat["SSBS"].to_numpy()].reset_index()
    assert len(q_cross) == 24861 and q_cross["SS"].nunique() == 445
    assert len(q_spat) == 31097 and q_spat["SS"].nunique() == 718

    # Part A: Dual-Scale Spatial Ceiling
    df_ceil, prec_tables = compute_dual_scale_ceiling(d, {"CrossStudy_NEE2026": q_cross, "SpatialBlock_Full31k": q_spat})

    # Part C: 10-m vs 1-km Percolation & Within-Study Correlations
    run_10m_percolation_and_reversal(d)

    # Part B: Full Frozen-Fold Phase 2 Benchmark on GB10 GPU
    oof_cross, audit_cross = run_regime_benchmark("CrossStudy_NEE2026", q_cross, p1_cross, full_lu=False)
    oof_spat, audit_spat = run_regime_benchmark("SpatialBlock_Full31k", q_spat, p1_spat, full_lu=True)

    # Evaluate ALL Phase 1 + Phase 2 models consistently
    summary_rows = []
    paired_rows = []
    strat_rows = []

    all_models_base = [
        "Nystrom_SBM", "Nystrom_BRM", "Nystrom_BTM",
        "B1_GLOBIO_PREDICTS_LMM", "B2_StaticLocal_GBDT", "B3_NaiveBuffer_GBDT",
        "B4_Metacommunity_RescueKernel", "B5_TheoryFactorized_CHANS_Distillation",
        "P2_M1_10m_PhysStruct_CHANS", "P2_M2_10m_AlphaEarth_LinearProbe",
        "P2_M3_10m_Full_GBDT", "P2_M4_10m_GPU_RSOnly_Neural",
        "P2_M4_10m_GPU_Factorized_NeuralCHANS", "P2_M5_10m_Hybrid_Distillation",
    ]

    for reg_name, oof_df in [("CrossStudy_NEE2026", oof_cross), ("SpatialBlock_Full31k", oof_spat)]:
        st_prec = prec_tables[reg_name]
        for tar in TARGETS:
            scores_map = {}
            for m in all_models_base:
                col = f"{tar}__{m}"
                if col not in oof_df.columns:
                    continue
                s = study_scores(oof_df, tar, col)
                scores_map[m] = s
                meas = aggregate_measures(oof_df, s, tar, col)
                fold_vals = [aggregate_measures(oof_df[oof_df["fold"] == i], s[s["fold"] == i], tar, col) for i in range(1, 6)]
                item = dict(
                    regime=reg_name, target=tar, model=m,
                    n_sites=len(oof_df), n_studies=len(s), n_rho_studies=int(s["rho"].count()),
                    **meas,
                )
                for mk in ("pooled_R2", "within_study_R2", "within_study_pair_concordance_halfcredit"):
                    vs = [fv[mk] for fv in fold_vals]
                    item[f"{mk}_fold_mean"] = float(np.mean(vs))
                    item[f"{mk}_fold_sd"] = float(np.std(vs, ddof=1))
                summary_rows.append(item)

                # Coordinate-precision stratified metrics (HighPrec_GPS vs Coarse_Rounded)
                for stratum in ("HighPrec_GPS", "Coarse_Rounded"):
                    st_ids = st_prec.index[st_prec["precision_stratum"] == stratum]
                    s_sub = s.loc[s.index.intersection(st_ids)]
                    df_sub = oof_df[oof_df["SS"].isin(st_ids)]
                    m_sub = aggregate_measures(df_sub, s_sub, tar, col)
                    strat_rows.append(dict(
                        regime=reg_name, stratum=stratum, target=tar, model=m,
                        n_sites=len(df_sub), n_studies=len(s_sub), **m_sub,
                    ))

            # Paired tests: every Phase 2 model vs Phase 1 B5_1km AND M5 vs all Phase 1 models!
            b5_key = "B5_TheoryFactorized_CHANS_Distillation"
            for m in [
                "P2_M1_10m_PhysStruct_CHANS", "P2_M2_10m_AlphaEarth_LinearProbe",
                "P2_M3_10m_Full_GBDT", "P2_M4_10m_GPU_RSOnly_Neural",
                "P2_M4_10m_GPU_Factorized_NeuralCHANS", "P2_M5_10m_Hybrid_Distillation",
            ]:
                for metric, delta, lo, hi, p in paired_study_test(scores_map[m], scores_map[b5_key]):
                    paired_rows.append(dict(
                        regime=reg_name, target=tar, model=m, comparator=b5_key,
                        metric=metric, model_minus_comparator=delta,
                        ci_low=lo, ci_high=hi, wilcoxon_p=p, n_studies=len(scores_map[b5_key]),
                    ))
            # Also M5 & M4 vs Nystrom_SBM, B1, B2, B3
            for m in ("P2_M4_10m_GPU_Factorized_NeuralCHANS", "P2_M5_10m_Hybrid_Distillation"):
                for comp in ("Nystrom_SBM", "Nystrom_BRM", "Nystrom_BTM", "B1_GLOBIO_PREDICTS_LMM", "B2_StaticLocal_GBDT", "B3_NaiveBuffer_GBDT"):
                    if comp not in scores_map:
                        continue
                    for metric, delta, lo, hi, p in paired_study_test(scores_map[m], scores_map[comp]):
                        paired_rows.append(dict(
                            regime=reg_name, target=tar, model=m, comparator=comp,
                            metric=metric, model_minus_comparator=delta,
                            ci_low=lo, ci_high=hi, wilcoxon_p=p, n_studies=len(scores_map[comp]),
                        ))

    df_sum = pd.DataFrame(summary_rows)
    df_pair = pd.DataFrame(paired_rows)
    df_strat = pd.DataFrame(strat_rows)
    df_sum.to_csv(OUT_DIR / "phase2_benchmark_summary.csv", index=False)
    df_pair.to_csv(OUT_DIR / "phase2_paired_significance.csv", index=False)
    df_strat.to_csv(OUT_DIR / "phase2_coord_precision_stratified.csv", index=False)

    print("\n=== PHASE 2 HEAD-TO-HEAD SUMMARY (CrossStudy_NEE2026) ===")
    v1 = df_sum[df_sum["regime"] == "CrossStudy_NEE2026"][
        ["target", "model", "pooled_R2", "pooled_Spearman", "within_study_R2", "within_study_rho_mean", "within_study_pair_concordance_halfcredit"]
    ]
    print(v1.to_string(index=False), flush=True)

    print("\n=== PHASE 2 HEAD-TO-HEAD SUMMARY (SpatialBlock_Full31k) ===")
    v2 = df_sum[df_sum["regime"] == "SpatialBlock_Full31k"][
        ["target", "model", "pooled_R2", "pooled_Spearman", "within_study_R2", "within_study_rho_mean", "within_study_pair_concordance_halfcredit"]
    ]
    print(v2.to_string(index=False), flush=True)

    # Part D: Strict Zero-Shot Cross-Database Transfer (PREDICTS -> BioTIME 2.0)
    run_biotime2_zeroshot(d)

    # Save complete reproducibility audit receipt
    audit = {
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "torch_version": torch.__version__,
        "lightgbm_version": lgb.__version__,
        "elapsed_seconds": round(time.time() - t0, 2),
        "input_hashes": {
            fn: hashlib.sha256((IN_DIR / fn).read_bytes()).hexdigest()
            for fn in [
                "alpha_all_species.parquet",
                "predicts_metacommunity_features.parquet",
                "predicts_10m_embeddings_features.parquet",
                "oof_predictions_CrossStudy_NEE2026.parquet",
                "oof_predictions_SpatialBlock_Full31k.parquet",
                "biotime2_external_cohort.parquet",
                "biotime2_10m_embeddings_features.parquet",
                "biotime2_1km_earthenv_features.parquet",
            ]
        },
        "fold_audits": {"CrossStudy_NEE2026": audit_cross, "SpatialBlock_Full31k": audit_spat},
    }
    (OUT_DIR / "phase2_run_audit.json").write_text(json.dumps(audit, indent=2))
    print(f"\n=== ALL PHASE 2 EXPERIMENTS COMPLETE IN {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
