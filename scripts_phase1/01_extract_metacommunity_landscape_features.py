"""Extract terrestrial landscape, connectivity, GPW and climate features by SSBS.

Run with Python, NumPy, SciPy, PyArrow, GDAL Python bindings and psutil.
Inputs are opened read-only. Only the two deliverables are published in data/processed.
"""

import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

START = time.perf_counter()

import numpy as np
import psutil
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from osgeo import gdal
from scipy import ndimage


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/nystrom2026/output"
EARTHENV = Path("E:/biodiversity_open_cache/paper10_earthenv")
OUTPUT = ROOT / "data/processed"
PARQUET = "predicts_metacommunity_features.parquet"
AUDIT = "feature_extraction_audit.json"
RADII = (1, 3, 5, 10, 25, 50)
LIMITS = np.array([1.2, 3, 5, 10, 25, 50])
SCALES = (2, 5, 15, 30)
COVERS = ("H_nat", "H_wood", "H_crop", "H_urb")
FRAGMENT = ("edge_density", "nat_std")
PATCH = ("percolation_giant_25km", "percolation_cohesion_25km",
         "percolation_n_patches_25km", "local_in_giant_25km")
LANDSCAPE = (
    [f"{name}_{r}km" for r in RADII for name in (*COVERS, "H_shannon")]
    + [f"rescue_exp_{ell}km" for ell in SCALES]
    + [f"rescue_contrast_{ell}km" for ell in (5, 15, 30)] + ["woody_rescue_15km"]
    + [f"{name}_{r}km" for r in (10, 25) for name in FRAGMENT] + list(PATCH)
)
FOUR_NEIGHBORS = ndimage.generate_binary_structure(2, 1)
X_KM, Y_KM = 111.320, 110.574
N_SITES, N_STUDIES = 31097, 718
MEMORY_LIMIT = 400_000_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def peak_rss():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def read_columns(path, columns):
    with pq.ParquetFile(path) as file:
        return file.read(columns=columns, use_threads=False)


def check_key(key, source):
    require(key.null_count == 0 and pc.count_distinct(key).as_py() == len(key),
            f"Null or duplicate SSBS in {source}")


def numeric(column):
    return column.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)


def read_sites():
    path = INPUT / "alpha_diversity/alpha_all_species.parquet"
    sites = read_columns(path, ["SSBS", "SS", "Longitude", "Latitude", "Predominant_land_use",
                                "Annual_precip_1km", "Annual_mean_temp_1km"])
    check_key(sites["SSBS"], path)
    require(sites.num_rows == N_SITES and pc.count_distinct(sites["SS"]).as_py() == N_STUDIES,
            "Unexpected alpha site or study count")
    features = {}
    joins = {}
    for radius in (1, 10, 50):
        prefix = f"Pop_density_{radius}km"
        path = INPUT / f"pop_density/pop_density_{radius}km.parquet"
        pop = read_columns(path, ["SSBS", prefix + "_2000", prefix + "_2020"])
        check_key(pop["SSBS"], path)
        index = pc.index_in(sites["SSBS"], value_set=pop["SSBS"])
        require(index.null_count == 0, f"Missing site key in {path}")
        first, last = (numeric(pc.take(pop[prefix + suffix], index))
                       for suffix in ("_2000", "_2020"))
        for values in (first, last):
            require(not np.isinf(values).any() and not (values < 0).any(), f"Invalid density in {path}")
        features[f"pop_vel_{radius}km"] = np.log1p(last) - np.log1p(first)
        joins[f"{radius}km"] = dict(input_rows=pop.num_rows, matched_sites=len(index),
                                    missing_2000=int(np.isnan(first).sum()), missing_2020=int(np.isnan(last).sum()))
    features["aridity_dm_1km"] = numeric(sites["Annual_precip_1km"]) / np.maximum(
        numeric(sites["Annual_mean_temp_1km"]) + 10.0, 1.0)
    return sites, features, joins


def open_rasters():
    gdal.UseExceptions()
    gdal.SetConfigOption("GDAL_PAM_ENABLED", "NO")
    gdal.SetConfigOption("GDAL_NUM_THREADS", "1")
    gdal.SetCacheMax(8 * 1024**2)
    datasets = []
    for k in range(1, 13):
        path = EARTHENV / f"consensus_full_class_{k:02d}.tif"
        ds = gdal.Open(str(path), gdal.GA_ReadOnly)
        band = ds.GetRasterBand(1)
        require(ds.RasterCount == 1 and band.DataType == gdal.GDT_Byte and band.GetNoDataValue() == 255,
                f"Unexpected band type or nodata in {path}")
        if datasets:
            base = datasets[0]
            require((ds.RasterXSize, ds.RasterYSize, ds.GetGeoTransform()) ==
                    (base.RasterXSize, base.RasterYSize, base.GetGeoTransform()) and
                    ds.GetSpatialRef().IsSame(base.GetSpatialRef()), f"Grid mismatch in {path}")
        datasets.append(ds)
    x0, sx, rx, y0, ry, sy = datasets[0].GetGeoTransform()
    require(np.allclose((x0, sx, rx, y0, ry, sy), (-180, 1/120, 0, 90, 0, -1/120))
            and datasets[0].GetSpatialRef().GetAuthorityCode(None) == "4326"
            and (datasets[0].RasterXSize, datasets[0].RasterYSize) == (43200, 17520),
            "Unexpected EarthEnv geographic grid")
    return datasets


def land_difference(values, land):
    """Difference per pixel along the last axis, using only adjacent land pairs."""
    pair = land[:, :-1] & land[:, 1:]
    step = np.where(pair, np.diff(values, axis=1), 0.0)
    delta = np.zeros_like(values)
    delta[:, 1:] += step
    delta[:, :-1] += step
    both = pair[:, :-1] & pair[:, 1:]
    delta[:, 1:-1] /= 1 + both.astype(np.uint8)
    return delta


@dataclass
class Tile:
    raw: np.ndarray
    land: np.ndarray
    weight: np.ndarray
    habitat: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    sx: float
    sy: float
    x0: float
    y0: float
    col0: int
    row0: int


def read_tile(datasets, positions):
    """Bound the union of site supports in one floor(lon), floor(lat) group."""
    base = datasets[0]
    x0, sx, _, y0, _, sy = base.GetGeoTransform()
    lon, lat = np.asarray(list(positions)).T
    pad_x = 50.0 / (X_KM * np.cos(np.radians(lat)))
    pad_y = 50.0 / Y_KM
    # Include a one-pixel finite-difference halo. Clip to the actual stored grid.
    i0 = max(0, math.floor(((lon - pad_x).min() - x0) / sx) - 1)
    i1 = min(base.RasterXSize, math.ceil(((lon + pad_x).max() - x0) / sx) + 1)
    j0 = max(0, math.floor((lat.max() + pad_y - y0) / sy) - 1)
    j1 = min(base.RasterYSize, math.ceil((lat.min() - pad_y - y0) / sy) + 1)
    shape = (j1 - j0, i1 - i0)
    raw = np.empty((12, *shape), dtype=np.uint8)
    for band, ds in zip(raw, datasets):
        ds.GetRasterBand(1).ReadAsArray(i0, j0, shape[1], shape[0], buf_obj=band)
    require(not ((raw > 100) & (raw != 255)).any(), "Unexpected EarthEnv class percentage")
    valid = (raw != 255).all(axis=0)
    water = raw[11].astype(np.float64)
    land_pct = np.clip(100.0 - water, 0, 100)
    land = valid & (land_pct >= 10)
    denominator = np.maximum(land_pct, 10)
    woody = raw[:4].sum(axis=0, dtype=np.uint16)
    shw = raw[4].astype(np.uint16) + raw[5] + raw[7]
    habitat = np.stack((woody + shw, woody, raw[6], raw[8])).astype(np.float64)
    np.divide(habitat, denominator, out=habitat)
    np.clip(habitat, 0, 1, out=habitat)
    shw_fraction = np.clip(shw / denominator, 0, 1)
    require(np.allclose(habitat[0][land], np.minimum(habitat[1][land] + shw_fraction[land], 1),
                        rtol=0, atol=3e-16), "Natural fraction differs from woody plus shrub/herb/wetland")
    gx = land_difference(habitat[0], land)
    gy = land_difference(habitat[0].T, land.T).T
    return Tile(raw[:11], land, land_pct / 100.0, habitat, gx, gy,
                x0 + (np.arange(i0, i1) + 0.5) * sx, y0 + (np.arange(j0, j1) + 0.5) * sy,
                sx, sy, x0, y0, i0, j0)


def connectivity(rows, cols, natural, distance, center):
    """Use the land pixels of one 25 km disc. Coordinates are tile-relative."""
    if not natural.any():
        return (0.0, 0.0, 0, 0)
    rr, cc = rows[natural], cols[natural]
    r0, c0 = rr.min(), cc.min()
    mask = np.zeros((rr.max() - r0 + 1, cc.max() - c0 + 1), dtype=bool)
    mask[rr - r0, cc - c0] = True
    labels, n = ndimage.label(mask, structure=FOUR_NEIGHBORS)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    giant = 1 + np.argmax(sizes[1:])
    local = 0
    nearby = np.flatnonzero((np.abs(rr - center[0]) <= 1) & (np.abs(cc - center[1]) <= 1))
    if nearby.size:
        nearest = nearby[np.argmin(distance[natural][nearby])]
        local = int(labels[rr[nearest] - r0, cc[nearest] - c0] == giant)
    return sizes[giant] / len(rows), sizes[giant] / len(rr), n, local


def site_features(tile, lon, lat):
    km_x = X_KM * math.cos(math.radians(lat))
    dx = (tile.lon - lon) * km_x
    dy = (tile.lat - lat) * Y_KM
    # Pixels outside this rectangle cannot enter any of the six circular discs.
    cc = np.flatnonzero(np.abs(dx) <= 50)
    rr = np.flatnonzero(np.abs(dy) <= 50)
    col_slice, row_slice = slice(cc[0], cc[-1] + 1), slice(rr[0], rr[-1] + 1)
    dist = np.hypot(dy[row_slice, None], dx[None, col_slice])
    ir, ic = np.nonzero(tile.land[row_slice, col_slice] & (dist <= 50))
    if ir.size == 0:
        return {}
    distance = dist[ir, ic]
    rows, cols = ir + rr[0], ic + cc[0]
    land_weight = tile.weight[rows, cols]
    habitat = tile.habitat[:, rows, cols]
    rings = np.searchsorted(LIMITS, distance, side="left")

    def cumulative_sum(values):
        return np.bincount(rings, weights=values, minlength=len(RADII)).cumsum()

    result = {}
    weight_sums = cumulative_sum(land_weight)
    for name, cover in zip(COVERS, habitat):
        sums = cumulative_sum(land_weight * cover)
        for r, total, weight in zip(RADII, sums, weight_sums):
            if weight:
                result[f"{name}_{r}km"] = total / weight

    # Raw class percentages already express cover per whole pixel. Pool them
    # across qualifying land pixels, then condition on their total non-water cover.
    class_sums = np.array([cumulative_sum(band[rows, cols]) for band in tile.raw])
    for r, mass in zip(RADII, class_sums.T):
        if mass.sum() > 0:
            p = mass[mass > 0] / mass.sum()
            result[f"H_shannon_{r}km"] = float(-(p * np.log(p)).sum())

    natural, woody = habitat[:2]
    for ell in SCALES:
        weights = land_weight * np.exp(-distance / ell)
        total = weights.sum()
        rescue = (weights * natural).sum() / total
        result[f"rescue_exp_{ell}km"] = rescue
        if ell in (5, 15, 30):
            result[f"rescue_contrast_{ell}km"] = rescue - result.get("H_nat_1km", np.nan)
        if ell == 15:
            result["woody_rescue_15km"] = (weights * woody).sum() / total

    for r in (10, 25):
        inside = distance <= r
        if not inside.any():
            continue
        rs, cs = rows[inside], cols[inside]
        values = natural[inside]
        gradient = np.hypot(tile.gx[rs, cs] / (tile.sx * km_x),
                            tile.gy[rs, cs] / (abs(tile.sy) * Y_KM))
        result[f"edge_density_{r}km"] = gradient.mean()
        result[f"nat_std_{r}km"] = values.std(ddof=0)
        if r == 25:
            center = (math.floor((lat - tile.y0) / tile.sy) - tile.row0,
                      math.floor((lon - tile.x0) / tile.sx) - tile.col0)
            result.update(zip(PATCH, connectivity(rs, cs, values >= 0.5, distance[inside], center)))
    return result


def extract_landscape(sites):
    lon, lat = (numeric(sites[c]) for c in ("Longitude", "Latitude"))
    valid = np.isfinite(lon) & np.isfinite(lat) & (np.abs(lon) <= 180) & (lat >= -56) & (lat <= 90)
    groups = defaultdict(lambda: defaultdict(list))
    for i in np.flatnonzero(valid):
        x, y = lon[i], lat[i]
        groups[(math.floor(x), math.floor(y))][(x, y)].append(i)
    features = {c: np.full(sites.num_rows, np.nan) for c in LANDSCAPE}
    datasets = open_rasters()
    max_window = (0, 0)
    count = 0
    for n, tile_key in enumerate(sorted(groups), start=1):
        positions = groups[tile_key]
        tile = read_tile(datasets, positions)
        if tile.land.size > math.prod(max_window):
            max_window = tile.land.shape
        for (x, y), indices in positions.items():
            for name, value in site_features(tile, x, y).items():
                features[name][indices] = value
            count += len(indices)
        del tile
        if n % 100 == 0 or n == len(groups):
            peak = peak_rss()
            print(f"Tiles {n}/{len(groups)}, sites {count}, elapsed {time.perf_counter()-START:.1f} s, "
                  f"peak RSS {peak/1e6:.1f} MB", flush=True)
            require(peak < MEMORY_LIMIT, "Process exceeded 400 MB peak RSS")
    datasets.clear()
    coverage = dict(raster_bounds_lon_lat=[-180, -56, 180, 90], in_bounds_sites=int(valid.sum()),
                    out_of_bounds_or_invalid_sites=int((~valid).sum()), below_minus_56=int((lat < -56).sum()),
                    unique_in_bounds_coordinates=sum(map(len, groups.values())), one_degree_tiles=len(groups),
                    largest_window_rows_cols=list(max_window),
                    in_bounds_without_land_by_radius={
                        f"{r}km": int(np.sum(valid & np.isnan(features[f"H_nat_{r}km"]))) for r in RADII})
    return features, coverage


def write_parquet(path, key, features):
    columns = {"SSBS": key}
    for name, values in features.items():
        missing = np.isnan(values)
        if name in PATCH[-2:]:
            dtype = np.int32 if name == PATCH[2] else np.int8
            values = np.where(missing, 0, values).astype(dtype)
        columns[name] = pa.array(values, mask=missing)
    pq.write_table(pa.table(columns), path, compression="zstd", row_group_size=4096)


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_parquet(path, sites, features):
    coverage, quantiles, sanity = {}, {}, {}
    q = [0.05, 0.25, 0.50, 0.75, 0.95]
    with pq.ParquetFile(path) as file:
        require(file.metadata.num_rows == N_SITES and file.schema_arrow.names == ["SSBS", *features],
                "Saved parquet shape or feature names differ")
        key = file.read(columns=["SSBS"], use_threads=False)["SSBS"]
        check_key(key, path)
        require(key.equals(sites["SSBS"]), "Saved SSBS keys differ from alpha site order")
        coverage["SSBS"] = 100.0
        for name, expected in features.items():
            col = file.read(columns=[name], use_threads=False)[name]
            values = numeric(col)
            require(np.array_equal(expected, values, equal_nan=True), f"Read-back mismatch in {name}")
            require(not np.isinf(values).any(), f"Infinite values in {name}")
            present = values[~np.isnan(values)]
            require(len(present) == N_SITES - col.null_count, f"Invalid parquet nulls in {name}")
            coverage[name] = 100.0 * len(present) / N_SITES
            quantiles[name] = dict(zip(("p05", "p25", "p50", "p75", "p95"),
                                       np.quantile(present, q).tolist() if present.size else [None] * 5))
            if name.startswith((*COVERS, "rescue_exp", "woody_rescue", "percolation_giant", "percolation_cohesion")):
                require(np.all((present >= -1e-12) & (present <= 1 + 1e-12)), f"Fraction bounds: {name}")
            if name.startswith("H_shannon"):
                require(np.all((present >= 0) & (present <= np.log(11) + 1e-12)), f"Entropy bounds: {name}")
            if name == "H_nat_10km":
                for label in ("Primary vegetation", "Cropland", "Urban"):
                    group = values[pc.equal(sites["Predominant_land_use"], label).to_numpy()]
                    sanity[label] = dict(sites=len(group), non_null=int(np.isfinite(group).sum()),
                                         mean_H_nat_10km=float(np.nanmean(group)))
    return coverage, quantiles, sanity


def main():
    sites, other, joins = read_sites()
    features, spatial = extract_landscape(sites)
    features.update(other)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT, prefix=".landscape-") as tmp:
        parquet_path = Path(tmp) / PARQUET
        audit_path = Path(tmp) / AUDIT
        write_parquet(parquet_path, sites["SSBS"], features)
        coverage, quantiles, sanity = verify_parquet(parquet_path, sites, features)
        audit = dict(
            row_count=sites.num_rows, study_count=pc.count_distinct(sites["SS"]).as_py(),
            feature_count=len(features), unique_SSBS=sites.num_rows, duplicate_SSBS=0, null_SSBS=0,
            keys_match_alpha_in_order=True, infinity_count=0, parquet_file=PARQUET,
            parquet_sha256=file_sha256(parquet_path), non_null_coverage_pct=coverage, quantiles=quantiles,
            sanity_by_predominant_land_use=sanity, earthenv=spatial, gpw_joins=joins,
            methods=dict(
                distance="Pixel centers, dx=(pixel_lon-site_lon)*111.320*cos(site_lat), dy=(pixel_lat-site_lat)*110.574; km.",
                minimum_disc="1 km uses d <= 1.2 km. All other radii use their named cutoff.",
                terrestrial="All 12 classes valid and land fraction >= 0.10. Habitat fractions clipped before weighting.",
                shannon="Pool raw cover of classes 1..11 over eligible pixels, normalize the 11 pooled masses, use natural log. Zero total mass is null.",
                gradients="Per km at site latitude. Central differences across land neighbors, one-sided at land boundaries, zero along an axis without adjacent land. Average magnitude over disc land.",
                connectivity="Four neighbors, natural fraction >= 0.5. Equal largest patches use first row-major label. Local membership uses the closest natural pixel in the containing pixel's 3x3, row-major on distance ties.",
                empty_support="No land gives null. Land with no natural pixels gives zero for all four percolation metrics.",
                aridity="Annual_precip_1km / max(Annual_mean_temp_1km + 10, 1), using source columns as stored.",
                quantiles="Linear quantiles of non-null numeric values. SSBS is a text identifier.",
            ),
        )
        audit["peak_rss_bytes"] = peak_rss()
        require(audit["peak_rss_bytes"] < MEMORY_LIMIT, "Process exceeded 400 MB peak RSS")
        audit["runtime_seconds"] = round(time.perf_counter() - START, 3)
        audit_path.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(parquet_path, OUTPUT / PARQUET)
        os.replace(audit_path, OUTPUT / AUDIT)
    print(f"\n{'Predominant land use':<21} {'Sites':>7} {'Non-null':>10} {'Mean H_nat_10km':>18}")
    for label, row in sanity.items():
        print(f"{label:<21} {row['sites']:7d} {row['non_null']:10d} {row['mean_H_nat_10km']:18.6f}")
    print(f"\n{sites.num_rows} unique SSBS, {len(features)} features, 0 infinities. "
          f"Runtime {time.perf_counter()-START:.2f} s, peak RSS {peak_rss()/1e6:.2f} MB.")
    print(f"SHA-256 {audit['parquet_sha256']}", flush=True)


if __name__ == "__main__":
    main()
