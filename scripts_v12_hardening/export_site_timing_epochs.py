"""Export per-site feature epochs and field visit-range table for all 31,097 PREDICTS and 6,443 BioTIME 2.0 sites."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_CSV = ROOT / "v1_2_methodological_hardening" / "tables" / "site_timing_epochs_predicts_and_biotime2.csv.gz"


def main():
    # 1) PREDICTS (31,097 sites)
    pr_path = ROOT / "data" / "nystrom2026" / "output" / "alpha_diversity" / "alpha_all_species.parquet"
    import pyarrow.parquet as pq
    cols = set(pq.read_schema(pr_path).names)
    use_cols = ["SSBS", "SS", "Sample_midpoint"] + [c for c in ("Sample_start_earliest", "Sample_end_latest") if c in cols]
    pr = pd.read_parquet(pr_path, columns=use_cols)
    s_mid = pd.to_datetime(pr["Sample_midpoint"], errors="coerce").dt.year
    s_start = pd.to_datetime(pr["Sample_start_earliest"], errors="coerce").dt.year if "Sample_start_earliest" in pr else s_mid
    s_end = pd.to_datetime(pr["Sample_end_latest"], errors="coerce").dt.year if "Sample_end_latest" in pr else s_mid
    df_pr = pd.DataFrame({
        "dataset": "PREDICTS",
        "site_id": pr["SSBS"].astype(str),
        "study_id": pr["SS"].astype(str),
        "first_year": s_start.fillna(s_mid).astype(int),
        "anchor_year": s_mid.astype(float),
        "last_year": s_end.fillna(s_mid).astype(int),
        "n_visit_years": 1,
        "alphaearth_main_year": 2020,
        "alphaearth_drift_endpoints": "2017-2020",
        "canopy_year": 2020,
        "worldcover_year": 2021,
        "gap_2020_minus_anchor_yr": 2020.0 - s_mid.astype(float),
    })

    # 2) BioTIME 2.0 (6,443 sites + exact raw visit ranges matching 45,750 site-years)
    import sys
    sys.path.insert(0, str(ROOT / "v1_2_methodological_hardening" / "scripts"))
    import timing_probes as tp
    bt_m, visits = tp.biotime()
    w = visits.groupby("SSBS")["YEAR"].agg(w_first="min", w_last="max", w_mean="mean", w_n="size").loc[bt_m["SSBS"]]
    assert len(bt_m) == 6443
    assert np.allclose(w["w_mean"].to_numpy(), bt_m["mean_year"].to_numpy(), atol=1e-12)
    assert (w["w_n"].to_numpy() == bt_m["n_years"].to_numpy()).all()
    assert (w["w_first"].to_numpy() == bt_m["first_year"].to_numpy()).all()
    assert (w["w_last"].to_numpy() == bt_m["last_year"].to_numpy()).all()

    df_bt = pd.DataFrame({
        "dataset": "BioTIME_2.0",
        "site_id": bt_m["SSBS"].astype(str),
        "study_id": bt_m["SS"].astype(str),
        "first_year": bt_m["first_year"].astype(int),
        "anchor_year": bt_m["mean_year"].astype(float),
        "last_year": bt_m["last_year"].astype(int),
        "n_visit_years": bt_m["n_years"].astype(int),
        "alphaearth_main_year": 2020,
        "alphaearth_drift_endpoints": "2017-2020",
        "canopy_year": 2020,
        "worldcover_year": 2021,
        "gap_2020_minus_anchor_yr": 2020.0 - bt_m["mean_year"].astype(float),
    })

    out = pd.concat([df_pr, df_bt], ignore_index=True)
    assert len(out) == 37540
    assert out.notna().all().all()
    out.to_csv(OUT_CSV, index=False, compression="gzip")
    print(f"Wrote {OUT_CSV.name}: {len(out)} rows ({len(df_pr)} PREDICTS + {len(df_bt)} BioTIME 2.0), {OUT_CSV.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
