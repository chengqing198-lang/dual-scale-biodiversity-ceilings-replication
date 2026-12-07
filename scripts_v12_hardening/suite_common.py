"""Read-only archive access and filesystem containment for the Line 10 audit."""
from pathlib import Path
import ast
import hashlib
import json
import os
import sys
import time
import types

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parent
PHASE = ROOT / "phase2_10m_embeddings"
AUDIT = ROOT.parent / "branch_orthoembed_did_discovery_funnel_20261207/methodological_feedback_audit/line9_and_10_screen"
RAW_VISITS = Path("E:/biodiversity_open_cache/paper9/phase2a/biotime2_terrestrial.parquet")
TMP = OUT / "runtime"
TMP.mkdir(exist_ok=True)
for key in ("TMP", "TEMP", "TMPDIR", "MPLCONFIGDIR", "TORCH_HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "XDG_CACHE_HOME", "JOBLIB_TEMP_FOLDER", "NUMBA_CACHE_DIR"):
    os.environ[key] = str(TMP)
for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "4"
os.environ.update(PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", MPLBACKEND="Agg")
dll_dir = str(Path(sys.prefix) / "Library/bin")
dll = os.add_dll_directory(dll_dir)
os.environ["PATH"] = dll_dir + os.pathsep + os.environ["PATH"]
os.chdir(OUT)
import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import pyarrow as pa

sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_common as common
pa.set_cpu_count(4)
pa.set_io_thread_count(2)
T = common.TARGET
CROSS, SPATIAL, COMPONENT = "CrossStudy_NEE2026", "SpatialBlock_Full31k", "ConnectedComponent_5deg_SpatialCV"
ARCH = dict(B5="B5_TheoryFactorized_CHANS_Distillation", M1="P2_M1_10m_PhysStruct_CHANS",
            M2="P2_M2_10m_AlphaEarth_LinearProbe", M3="P2_M3_10m_Full_GBDT",
            M4="P2_M4_10m_GPU_Factorized_NeuralCHANS", M5="P2_M5_10m_Hybrid_Distillation",
            Nystrom_SBM="Nystrom_SBM")
EXT = dict(B5="ZS_1km_EarthEnv_Ridge", M1="ZS_10m_PhysStruct_Ridge", M2="ZS_10m_AlphaEarth_Probe",
           M4="ZS_10m_GPU_MicroFoundationNet", M5="ZS_10m_Hybrid_RS_Distillation")
BASE = "1km_CHANS_Ridge"
STRICT = [BASE, "M1_10m_PhysStruct", "M2_10m_AlphaEarth", "M3_10m_FullGBDT", "M5_10m_CPU_Distillation"]
CAN, HAB = "canopy_mean_150m", "H_nat_1km"
TABLES = [OUT / "tables" / ("Table_" + x + ".csv") for x in (
    "S8_Timing_And_Cohort_Lag_Sensitivity", "S9_Between_Within_And_Biome_Shortcut_Audit",
    "S10a_CoordDisjoint_And_ConnectedComponent_Spatial_Audit", "S10b_Strict_DoubleNested_Refit_Comparison",
    "S11_OOF_Frozen_Percolation_Threshold_Validation")]
def original_symbols(names, extra=None):
    """Load only pure definitions. The upstream GPU module initializes output paths at import."""
    path = PHASE / "scripts/02_phase2_10m_gpu_benchmark.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    env = dict(np=np, pd=pd, stats=stats, optimize=optimize, linalg=linalg, GroupKFold=GroupKFold)
    env.update(extra or {})
    nodes = []
    for n in tree.body:
        key = n.targets[0].id if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) else getattr(n, "name", None)
        if key in names:
            nodes.append(n)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), env)
    assert set(names) <= env.keys()
    return types.SimpleNamespace(**env)

ref = original_symbols("WC_CLASSES AEF_10M AEF_150M AEF_GEOM CANOPY_10M WC_10M_NUM STRUCT_10M FoldEncoder add_10m_indicators build_aef_probe_matrix build_micro_tensor center_by_group _solve_nnls fit_nnls_fusion study_scores".split())

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def snapshot():
    paths = [RAW_VISITS]
    for root in (ROOT, AUDIT):
        paths += [p for p in root.rglob("*") if not p.is_relative_to(OUT) and p.is_file()]
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in paths}

def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                               default=lambda x: x.tolist() if hasattr(x, "tolist") else x.item()), encoding="utf8")

def join(d, e):
    r = d.merge(e, on="SSBS", how="left", validate="1:1", indicator=True)
    assert r.pop("_merge").eq("both").all()
    return r

def master():
    d = common.load()
    year = pd.read_parquet(common.DATA/"nystrom2026/output/alpha_diversity/alpha_all_species.parquet", columns=["SSBS","Sample_midpoint"])
    year["year"] = pd.to_datetime(year.pop("Sample_midpoint")).dt.year
    return ref.add_10m_indicators(join(join(d, year), pd.read_parquet(PHASE/"data/predicts_10m_embeddings_features.parquet")))

def archived(name):
    path = PHASE/"results/predictions"/("biotime2_zeroshot_predictions.parquet" if name=="BioTIME" else f"oof_phase2_{name}.parquet")
    import pyarrow.parquet as pq
    cols = pq.read_schema(path).names
    keep = ["SSBS","SS","fold",*T] + [c for c in ("spatial_block","dist_to_predicts_km") if c in cols]
    models = EXT if name=="BioTIME" else ARCH
    keep += [f"{t}__{m}" for t in T for m in models.values() if f"{t}__{m}" in cols]
    return pd.read_parquet(path, columns=keep)

def components(d):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    study = pd.factorize(d.SS, sort=True)[0]
    cell = pd.factorize(pd.MultiIndex.from_frame(np.floor(d[["Longitude","Latitude"]]/5).astype(int)), sort=True)[0]
    offset = study.max()+1
    n = offset+cell.max()+1
    graph = coo_matrix((np.ones(len(d)), (study, offset+cell)), shape=(n,n))
    _, labels = connected_components(graph, directed=False)
    group = labels[study]
    assert np.array_equal(group,labels[offset+cell])
    fold = np.zeros(len(d), int)
    for k,(_,v) in enumerate(GroupKFold(5).split(d, groups=group),1):
        fold[v]=k
    frame = pd.DataFrame(dict(study=study, cell=cell, component=group, fold=fold))
    assert frame.groupby("study").fold.nunique().max()==frame.groupby("cell").fold.nunique().max()==1
    sizes=frame.groupby("component").agg(sites=("study","size"), studies=("study","nunique"), cells=("cell","nunique"))
    return fold, dict(count=len(sizes), max_component_sites=int(sizes.sites.max()), max_component_studies=int(sizes.studies.max()),
                      split_studies=0, split_cells=0, folds=frame.groupby("fold").agg(sites=("study","size"),studies=("study","nunique"),cells=("cell","nunique"),components=("component","nunique")).to_dict("index"))

def aligned(d,name,with_predictions=False):
    if name==COMPONENT:
        return d.assign(fold=components(d)[0])
    a=archived(name)
    original=d.set_index("SSBS").loc[a.SSBS].reset_index()
    assert np.array_equal(original.SS,a.SS) and np.allclose(original[T],a[T],atol=1e-11,rtol=0)
    extra=[c for c in a if c not in original] if with_predictions else ["fold","spatial_block"]
    return pd.concat([original,a[extra]],axis=1)

