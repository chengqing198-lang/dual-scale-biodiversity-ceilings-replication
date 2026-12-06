"""
Phase 2 Step 2.2: Full 31,097-Site 10-Meter Multi-Scale Feature Extraction via GEE.
Sources (100% real public Earth Observation products):
  1. Google AlphaEarth Foundations 10-m 64-D Satellite Embeddings v1 (2020 & 2017)
     GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL
  2. ETH Global Canopy Height 2020 10-m (Lang et al. 2023 Nature Ecology & Evolution)
     users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1
  3. ESA WorldCover 10-m v200 (2021)
     ESA/WorldCover/v200

Resumable per-chunk parquet checkpointing (spatial-sorted 250-site chunks, atomic writes,
automatic backoff + sub-chunk fallback on transient GEE errors).
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import ee
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PHASE2 = ROOT / "phase2_10m_embeddings"
DATA_DIR = PHASE2 / "data"
CHUNK_DIR = DATA_DIR / "gee_chunks"
PREDICTS_PATH = ROOT / "data/nystrom2026/output/alpha_diversity/alpha_all_species.parquet"
OUT_PARQUET = DATA_DIR / "predicts_10m_embeddings_features.parquet"
OUT_AUDIT = DATA_DIR / "feature_10m_extraction_audit.json"

AEF_BANDS = [f"A{i:02d}" for i in range(64)]
WC_CLASSES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]


def build_gee_layers():
    aef20 = (
        ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
        .filterDate("2020-01-01", "2021-01-01")
        .mosaic()
    )
    aef17 = (
        ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
        .filterDate("2017-01-01", "2018-01-01")
        .mosaic()
    )
    ch = ee.Image("users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1").toFloat().rename("canopy")
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().rename("wc_class")

    is_nat = (
        wc.eq(10).Or(wc.eq(20)).Or(wc.eq(30)).Or(wc.eq(90)).Or(wc.eq(95)).Or(wc.eq(100))
        .toFloat().rename("wc_nat")
    )
    is_tree = wc.eq(10).Or(wc.eq(95)).toFloat().rename("wc_tree")
    is_crop = wc.eq(40).toFloat().rename("wc_crop")
    is_urb = wc.eq(50).toFloat().rename("wc_urb")
    wc_ind = ee.Image.cat([wc.eq(c).toFloat().rename(f"wc_c{c}") for c in WC_CLASSES])
    aef_drift = (
        ee.Image.constant(1.0)
        .subtract(aef17.multiply(aef20).reduce(ee.Reducer.sum()))
        .rename("aef_drift_17_20")
    )

    img_pt = ee.Image.cat([
        aef20,
        aef_drift,
        ch.rename("canopy_10m"),
        wc.toFloat().rename("wc_class_10m"),
    ])
    img_50 = ee.Image.cat([aef20, ch, is_nat, is_tree, is_crop, is_urb])
    img_150 = ee.Image.cat([aef20, ch, is_nat, is_tree, is_crop, is_urb, wc_ind])
    img_500 = ee.Image.cat([aef20, ch, is_nat, is_tree, is_crop, is_urb])
    img_s50 = is_nat.rename("wc_edge_std_50m")
    img_s150 = ee.Image.cat([ch.rename("canopy_std_150m"), is_nat.rename("wc_edge_std_150m")])
    img_s500 = ee.Image.cat([ch.rename("canopy_std_500m"), is_nat.rename("wc_edge_std_500m")])
    return img_pt, img_50, img_s50, img_150, img_s150, img_500, img_s500


def to_dicts(fc):
    return fc.toList(fc.size()).map(lambda f: ee.Feature(f).toDictionary())


def extract_subbatch(sub_df: pd.DataFrame, layers, tile_scale: int = 2) -> pd.DataFrame:
    img_pt, img_50, img_s50, img_150, img_s150, img_500, img_s500 = layers
    pts = [
        ee.Feature(
            ee.Geometry.Point([float(r.Longitude), float(r.Latitude)]),
            {"SSBS": str(r.SSBS)},
        )
        for r in sub_df.itertuples(index=False)
    ]
    fc0 = ee.FeatureCollection(pts)
    fc50 = fc0.map(lambda f: f.buffer(50))
    fc150 = fc0.map(lambda f: f.buffer(150))
    fc500 = fc0.map(lambda f: f.buffer(500))

    bundle = ee.Dictionary({
        "pt": to_dicts(img_pt.reduceRegions(fc0, ee.Reducer.first(), scale=10, tileScale=tile_scale)),
        "m50": to_dicts(img_50.reduceRegions(fc50, ee.Reducer.mean(), scale=10, tileScale=tile_scale)),
        "s50": to_dicts(img_s50.reduceRegions(fc50, ee.Reducer.stdDev(), scale=10, tileScale=tile_scale)),
        "m150": to_dicts(img_150.reduceRegions(fc150, ee.Reducer.mean(), scale=10, tileScale=tile_scale)),
        "s150": to_dicts(img_s150.reduceRegions(fc150, ee.Reducer.stdDev(), scale=10, tileScale=tile_scale)),
        "m500": to_dicts(img_500.reduceRegions(fc500, ee.Reducer.mean(), scale=20, tileScale=tile_scale)),
        "s500": to_dicts(img_s500.reduceRegions(fc500, ee.Reducer.stdDev(), scale=20, tileScale=tile_scale)),
    }).getInfo()

    def _to_df(rows, cols_expected=None):
        d = pd.DataFrame(rows)
        if "SSBS" not in d.columns:
            d["SSBS"] = sub_df["SSBS"].astype(str).to_numpy()
        d["SSBS"] = d["SSBS"].astype(str)
        if cols_expected is not None:
            for c in cols_expected:
                if c not in d.columns:
                    d[c] = np.nan
        return d.set_index("SSBS").reindex(sub_df["SSBS"].astype(str).to_numpy())

    df_pt = _to_df(bundle["pt"], AEF_BANDS + ["aef_drift_17_20", "canopy_10m", "wc_class_10m"])
    df_m50 = _to_df(bundle["m50"], AEF_BANDS + ["canopy", "wc_nat", "wc_tree", "wc_crop", "wc_urb"])
    df_s50 = _to_df(bundle["s50"], ["stdDev"])
    df_m150 = _to_df(
        bundle["m150"],
        AEF_BANDS + ["canopy", "wc_nat", "wc_tree", "wc_crop", "wc_urb"] + [f"wc_c{c}" for c in WC_CLASSES],
    )
    df_s150 = _to_df(bundle["s150"], ["canopy_std_150m", "wc_edge_std_150m"])
    df_m500 = _to_df(bundle["m500"], AEF_BANDS + ["canopy", "wc_nat", "wc_tree", "wc_crop", "wc_urb"])
    df_s500 = _to_df(bundle["s500"], ["canopy_std_500m", "wc_edge_std_500m"])

    # Note: single-band reduceRegions returns property named 'stdDev' or band name depending on GEE version
    s50_col = "wc_edge_std_50m" if "wc_edge_std_50m" in df_s50.columns else "stdDev"

    # Compute exact multi-scale AlphaEarth spherical geometry
    e10 = df_pt[AEF_BANDS].to_numpy(dtype=np.float64)
    e50 = df_m50[AEF_BANDS].to_numpy(dtype=np.float64)
    e150 = df_m150[AEF_BANDS].to_numpy(dtype=np.float64)
    e500 = df_m500[AEF_BANDS].to_numpy(dtype=np.float64)

    def _geom_stats(e_focal, e_ctx):
        norm_f = np.sqrt(np.sum(e_focal * e_focal, axis=1))
        norm_c = np.sqrt(np.sum(e_ctx * e_ctx, axis=1))
        dot_fc = np.sum(e_focal * e_ctx, axis=1)
        denom = np.maximum(norm_f * norm_c, 1e-8)
        cos_sim = np.where(np.isfinite(dot_fc) & (norm_f > 1e-6) & (norm_c > 1e-6), dot_fc / denom, np.nan)
        disp = np.where(np.isfinite(norm_c), 1.0 - norm_c, np.nan)
        l2 = np.sqrt(np.sum((e_focal - e_ctx) ** 2, axis=1))
        return norm_c, disp, cos_sim, l2

    n50, d50, c50, l50 = _geom_stats(e10, e50)
    n150, d150, c150, l150 = _geom_stats(e10, e150)
    n500, d500, c500, l500 = _geom_stats(e10, e500)
    norm_10m = np.sqrt(np.sum(e10 * e10, axis=1))

    # Shannon diversity of ESA WorldCover classes inside 150-m circle
    p_wc = df_m150[[f"wc_c{c}" for c in WC_CLASSES]].to_numpy(dtype=np.float64)
    p_sum = np.nansum(p_wc, axis=1, keepdims=True)
    p_norm = np.where(p_sum > 0, np.nan_to_num(p_wc, nan=0.0) / np.maximum(p_sum, 1e-9), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        shannon = -np.sum(np.where(p_norm > 0, p_norm * np.log(np.maximum(p_norm, 1e-12)), 0.0), axis=1)
    shannon = np.where(np.squeeze(p_sum) > 0, shannon, np.nan)

    out = {"SSBS": df_pt.index.to_numpy()}
    for i, b in enumerate(AEF_BANDS):
        out[f"aef_10m_{b}"] = e10[:, i].astype(np.float32)
    for i, b in enumerate(AEF_BANDS):
        out[f"aef_150m_{b}"] = e150[:, i].astype(np.float32)

    out.update({
        "aef_norm_10m": norm_10m.astype(np.float32),
        "aef_norm_50m": n50.astype(np.float32),
        "aef_norm_150m": n150.astype(np.float32),
        "aef_norm_500m": n500.astype(np.float32),
        "aef_disp_50m": d50.astype(np.float32),
        "aef_disp_150m": d150.astype(np.float32),
        "aef_disp_500m": d500.astype(np.float32),
        "aef_cos_50m": c50.astype(np.float32),
        "aef_cos_150m": c150.astype(np.float32),
        "aef_cos_500m": c500.astype(np.float32),
        "aef_l2dist_50m": l50.astype(np.float32),
        "aef_l2dist_150m": l150.astype(np.float32),
        "aef_l2dist_500m": l500.astype(np.float32),
        "aef_drift_17_20": df_pt["aef_drift_17_20"].to_numpy(dtype=np.float32),
        # ETH 10-m Canopy Height
        "canopy_10m": df_pt["canopy_10m"].to_numpy(dtype=np.float32),
        "canopy_mean_50m": df_m50["canopy"].to_numpy(dtype=np.float32),
        "canopy_mean_150m": df_m150["canopy"].to_numpy(dtype=np.float32),
        "canopy_mean_500m": df_m500["canopy"].to_numpy(dtype=np.float32),
        "canopy_std_150m": df_s150["canopy_std_150m"].to_numpy(dtype=np.float32),
        "canopy_std_500m": df_s500["canopy_std_500m"].to_numpy(dtype=np.float32),
        # ESA WorldCover 10-m v200
        "wc_class_10m": df_pt["wc_class_10m"].to_numpy(dtype=np.float32),
        "wc_nat_50m": df_m50["wc_nat"].to_numpy(dtype=np.float32),
        "wc_nat_150m": df_m150["wc_nat"].to_numpy(dtype=np.float32),
        "wc_nat_500m": df_m500["wc_nat"].to_numpy(dtype=np.float32),
        "wc_tree_50m": df_m50["wc_tree"].to_numpy(dtype=np.float32),
        "wc_tree_150m": df_m150["wc_tree"].to_numpy(dtype=np.float32),
        "wc_tree_500m": df_m500["wc_tree"].to_numpy(dtype=np.float32),
        "wc_crop_50m": df_m50["wc_crop"].to_numpy(dtype=np.float32),
        "wc_crop_150m": df_m150["wc_crop"].to_numpy(dtype=np.float32),
        "wc_crop_500m": df_m500["wc_crop"].to_numpy(dtype=np.float32),
        "wc_urb_50m": df_m50["wc_urb"].to_numpy(dtype=np.float32),
        "wc_urb_150m": df_m150["wc_urb"].to_numpy(dtype=np.float32),
        "wc_urb_500m": df_m500["wc_urb"].to_numpy(dtype=np.float32),
        "wc_edge_std_50m": df_s50[s50_col].to_numpy(dtype=np.float32),
        "wc_edge_std_150m": df_s150["wc_edge_std_150m"].to_numpy(dtype=np.float32),
        "wc_edge_std_500m": df_s500["wc_edge_std_500m"].to_numpy(dtype=np.float32),
        "wc_shannon_150m": shannon.astype(np.float32),
    })
    res = pd.DataFrame(out)
    # Derived edge & structural contrast ratios
    res["canopy_edge_50m"] = (res["canopy_10m"] - res["canopy_mean_50m"]).astype(np.float32)
    res["canopy_edge_150m"] = (res["canopy_10m"] - res["canopy_mean_150m"]).astype(np.float32)
    res["canopy_edge_500m"] = (res["canopy_10m"] - res["canopy_mean_500m"]).astype(np.float32)
    res["canopy_cv_150m"] = (res["canopy_std_150m"] / (res["canopy_mean_150m"] + 1.0)).astype(np.float32)
    res["wc_nat_contrast_50_500m"] = (res["wc_nat_50m"] - res["wc_nat_500m"]).astype(np.float32)
    return res


def process_chunk(chunk_idx: int, chunk_df: pd.DataFrame, out_path: Path, layers, max_retries: int = 5):
    if out_path.exists():
        try:
            chk = pd.read_parquet(out_path, columns=["SSBS"])
            if len(chk) == len(chunk_df):
                return chunk_idx, 0.0, "CACHED", len(chk)
        except Exception:
            out_path.unlink(missing_ok=True)

    t0 = time.time()
    last_err = None
    for attempt in range(max_retries):
        try:
            ts = 2 if attempt < 2 else 4
            res = extract_subbatch(chunk_df, layers, tile_scale=ts)
            tmp = out_path.with_suffix(".parquet.tmp")
            res.to_parquet(tmp, index=False)
            tmp.replace(out_path)
            return chunk_idx, time.time() - t0, "OK", len(res)
        except Exception as e:
            last_err = str(e)
            # If memory/payload error on 250 sites, split into 50-site sub-batches
            if any(k in last_err.lower() for k in ["memory", "too large", "payload", "timed out", "deadline"]):
                try:
                    parts = []
                    for s in range(0, len(chunk_df), 50):
                        parts.append(extract_subbatch(chunk_df.iloc[s : s + 50], layers, tile_scale=4))
                    res = pd.concat(parts, ignore_index=True)
                    tmp = out_path.with_suffix(".parquet.tmp")
                    res.to_parquet(tmp, index=False)
                    tmp.replace(out_path)
                    return chunk_idx, time.time() - t0, "OK_SPLIT50", len(res)
                except Exception as e2:
                    last_err = f"{last_err} | split50: {e2}"
            sleep_s = min(60.0, 2.0 * (2 ** attempt))
            time.sleep(sleep_s)
    raise RuntimeError(f"Chunk {chunk_idx} failed after {max_retries} attempts: {last_err}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default="massive-pen-497711-a0")
    parser.add_argument("--chunk-size", type=int, default=250)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--input-parquet", default=str(PREDICTS_PATH))
    parser.add_argument("--id-col", default="SSBS")
    parser.add_argument("--out-parquet", default=str(OUT_PARQUET))
    parser.add_argument("--out-audit", default=str(OUT_AUDIT))
    parser.add_argument("--chunk-dir", default=str(CHUNK_DIR))
    args = parser.parse_args()

    chunk_dir = Path(args.chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = Path(args.out_parquet)
    out_audit = Path(args.out_audit)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)

    ee.Initialize(project=args.project)
    layers = build_gee_layers()

    raw = pd.read_parquet(args.input_parquet, columns=[args.id_col, "Longitude", "Latitude"])
    raw = raw.rename(columns={args.id_col: "SSBS"}).copy()
    raw["SSBS"] = raw["SSBS"].astype(str)
    orig_order = raw["SSBS"].to_numpy()
    assert len(raw) == len(np.unique(orig_order)), "ID column must be unique!"

    # Spatial tile sort makes GEE cache hit rate ~3x higher
    work = raw.assign(
        _lat_bin=np.floor(raw["Latitude"].to_numpy() * 2.0),
        _lon_bin=np.floor(raw["Longitude"].to_numpy() * 2.0),
    ).sort_values(["_lat_bin", "_lon_bin", "Latitude", "Longitude"], kind="mergesort").reset_index(drop=True)

    n_chunks = math.ceil(len(work) / args.chunk_size)
    chunks = [
        (i, work.iloc[i * args.chunk_size : (i + 1) * args.chunk_size][["SSBS", "Longitude", "Latitude"]].reset_index(drop=True),
         chunk_dir / f"chunk_{i:04d}.parquet")
        for i in range(n_chunks)
    ]

    t_start = time.time()
    print(f"Starting 10-m GEE extraction: {len(work)} sites in {n_chunks} chunks (size={args.chunk_size}, workers={args.workers})", flush=True)

    done = 0
    cached = 0
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_chunk, idx, dfc, p, layers): idx for idx, dfc, p in chunks}
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            try:
                cidx, dt, status, nrows = fut.result()
                done += 1
                if status == "CACHED":
                    cached += 1
                if done % 10 == 0 or done == n_chunks:
                    elapsed = time.time() - t_start
                    rate = done / max(elapsed, 1e-6)
                    eta = (n_chunks - done) / max(rate, 1e-6)
                    print(f"[{done:3d}/{n_chunks}] chunk={cidx:04d} status={status} dt={dt:.2f}s | elapsed={elapsed:.1f}s ETA={eta:.1f}s", flush=True)
            except Exception as e:
                failed.append((idx, str(e)))
                print(f"[FAIL] chunk={idx:04d}: {e}", flush=True)

    if failed:
        print(f"ERROR: {len(failed)} chunks failed! Re-run to resume. First error: {failed[0]}", flush=True)
        sys.exit(2)

    # Assemble in exact original order
    dfs = [pd.read_parquet(chunk_dir / f"chunk_{i:04d}.parquet") for i in range(n_chunks)]
    full = pd.concat(dfs, ignore_index=True)
    full = full.set_index("SSBS").loc[orig_order].reset_index()
    if args.id_col != "SSBS":
        full = full.rename(columns={"SSBS": args.id_col})

    # Verify exact 1:1 row alignment
    assert len(full) == len(orig_order), f"Row mismatch: {len(full)} vs {len(orig_order)}"
    assert np.array_equal(full[args.id_col].astype(str).to_numpy(), orig_order), "ID order mismatch!"

    full.to_parquet(out_parquet, index=False)
    sha256 = hashlib.sha256(out_parquet.read_bytes()).hexdigest()

    # Build strict audit report
    num_cols = [c for c in full.columns if c != args.id_col]
    missing_counts = {c: int(full[c].isna().sum()) for c in num_cols}
    nonfinite_inf = {c: int(np.isinf(full[c].to_numpy(dtype=np.float64)).sum()) for c in num_cols}
    assert sum(nonfinite_inf.values()) == 0, "Found +/-inf values!"

    audit = {
        "script": str(Path(__file__).resolve()),
        "input_parquet": str(args.input_parquet),
        "output_parquet": str(out_parquet),
        "output_sha256": sha256,
        "output_bytes": int(out_parquet.stat().st_size),
        "n_rows": int(len(full)),
        "n_features": int(len(num_cols)),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "cached_chunks": int(cached),
        "total_chunks": int(n_chunks),
        "sources": [
            "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL (2020 & 2017, 10m)",
            "users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1 (2020, 10m)",
            "ESA/WorldCover/v200 (2021, 10m)",
        ],
        "coverage_summary": {
            "aef_10m_A00_nonnull": int(full["aef_10m_A00"].notna().sum()),
            "aef_10m_A00_pct": round(100.0 * full["aef_10m_A00"].notna().mean(), 4),
            "aef_150m_A00_nonnull": int(full["aef_150m_A00"].notna().sum()),
            "aef_drift_17_20_nonnull": int(full["aef_drift_17_20"].notna().sum()),
            "canopy_10m_nonnull": int(full["canopy_10m"].notna().sum()),
            "canopy_10m_pct": round(100.0 * full["canopy_10m"].notna().mean(), 4),
            "wc_class_10m_nonnull": int(full["wc_class_10m"].notna().sum()),
            "wc_class_10m_pct": round(100.0 * full["wc_class_10m"].notna().mean(), 4),
            "wc_nat_150m_nonnull": int(full["wc_nat_150m"].notna().sum()),
        },
        "sanity_stats": {
            "aef_norm_10m_median": float(np.nanmedian(full["aef_norm_10m"])),
            "aef_norm_10m_min": float(np.nanmin(full["aef_norm_10m"])),
            "aef_norm_10m_max": float(np.nanmax(full["aef_norm_10m"])),
            "aef_disp_150m_median": float(np.nanmedian(full["aef_disp_150m"])),
            "aef_cos_150m_median": float(np.nanmedian(full["aef_cos_150m"])),
            "canopy_10m_median": float(np.nanmedian(full["canopy_10m"])),
            "canopy_10m_p95": float(np.nanpercentile(full["canopy_10m"].dropna(), 95)),
            "wc_nat_150m_mean": float(np.nanmean(full["wc_nat_150m"])),
            "wc_shannon_150m_mean": float(np.nanmean(full["wc_shannon_150m"])),
        },
        "missing_counts_top15": dict(sorted(missing_counts.items(), key=lambda kv: -kv[1])[:15]),
    }
    out_audit.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"DONE! Saved {out_parquet} ({len(full)} x {len(num_cols)}, {audit['output_bytes']/1e6:.2f} MB, sha256={sha256[:16]}...)", flush=True)
    print(json.dumps(audit["coverage_summary"], indent=2), flush=True)
    print(json.dumps(audit["sanity_stats"], indent=2), flush=True)


if __name__ == "__main__":
    main()
