"""Shared read-only inputs and low-memory study-block linear algebra."""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "2"
import json
import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
from scipy import linalg, optimize, sparse
from sklearn.model_selection import GroupKFold

pa.set_cpu_count(2)
pa.set_io_thread_count(2)
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TABLE = ROOT / "results/tables"
PRED = ROOT / "results/predictions"
RUNS = DATA / "nystrom2026/saved_runs"
TARGET = ["Scaled_Geometric_mean_abundance", "Scaled_Species_richness",
          "log1p_Species_richness"]
LU = [f"{lu}_{i} use" for lu in ["Primary vegetation", "Secondary vegetation",
      "Cropland", "Pasture"] for i in ["Minimal", "Light", "Intense"]
      if (lu,i) != ("Primary vegetation","Minimal")] + ["Urban_All uses"]
CORE = ["Pop_density_10km_log","Road_density_10km_log","Annual_mean_temp_1km",
        "Temp_seasonality_1km","Annual_precip_1km","Precip_seasonality_1km",
        "Elevation_1km","Terrain_roughness_1km"]
ENV = CORE + ["Max_temp_warmest_month_1km","Min_temp_coldest_month_1km",
              "Precip_wettest_month_1km","Precip_driest_month_1km","Slope_1km",
              "Terrain_ruggedness_index_1km","aridity_dm_1km"]
CTX = ["Biome","Realm","UN_subregion","Wilderness_area","Hotspot","Study_common_taxon"]
PROTO_CAT = ["Rank_of_study_common_taxon","Sampling_method"]
RAW_LOG = ["Sampling_effort","Max_linear_extent_metres","Years_since_fragmentation_or_conversion",
           "Habitat_patch_area_square_metres","Km_to_nearest_edge_of_habitat"]
PROTO = ["log_Sampling_effort","Rescaled_sampling_effort","log_Max_linear_extent_metres",
         "missing_Max_linear_extent_metres"]
RAD = [1,3,5,10,25,50]
RAW = [f"H_{name}_{r}km" for name in ["nat","wood","crop","urb"] for r in RAD]
KERN = ([f"rescue_exp_{r}km" for r in [2,5,15,30]] +
        [f"rescue_contrast_{r}km" for r in [5,15,30]] +
        ["woody_rescue_15km","percolation_giant_25km","percolation_cohesion_25km",
         "percolation_n_patches_25km","local_in_giant_25km"] +
        [f"{k}_{r}km" for k in ["edge_density","nat_std"] for r in [10,25]] +
        [f"H_shannon_{r}km" for r in RAD])
DENS = [f"{k}_density_{r}km_log" for k in ["Pop","Road"] for r in [1,10,50]]
CHANS = DENS + [f"pop_vel_{r}km" for r in [1,10,50]] + [
    f"{k}_{v}" for v in RAW_LOG[2:] for k in ["log","missing"]]
LANDCAT = ["Predominant_land_use","Use_intensity"]
CAT = set(CTX+PROTO_CAT+LANDCAT+["Ecoregion","unrepresented_LU"])
HGRID = [.15,.20,.25,.30,.35]


def load():
    cols = list(dict.fromkeys(["SSBS","SS","Longitude","Latitude",*TARGET[:2],
        "Species_richness","Study_max_Species_richness","Study_max_Geometric_mean_abundance",
        "Primary vegetation_Minimal use","Ecoregion",*LU,*ENV[:-1],*CTX,*LANDCAT,
        *PROTO_CAT,*RAW_LOG,"Rescaled_sampling_effort",*DENS]))
    a = pd.read_parquet(DATA / "nystrom2026/output/alpha_diversity/alpha_all_species.parquet",
                        columns=cols)
    b = pd.read_parquet(DATA / "processed/predicts_metacommunity_features.parquet")
    assert len(a)==len(b)==31097 and a.SS.nunique()==718
    d = a.merge(b, on="SSBS", validate="one_to_one")
    assert len(d)==31097 and not d[["SSBS","SS"]].isna().any().any()
    d[TARGET[2]] = np.log1p(d.Species_richness)
    for k in RAW_LOG:
        x = pd.to_numeric(d[k],errors="raise")
        if k=="Habitat_patch_area_square_metres":
            x=x.where(x>=0)
        if k=="Km_to_nearest_edge_of_habitat":
            d["log_"+k] = np.sign(x)*np.log1p(abs(x))
        else:
            assert (x.dropna()>=0).all(), k
            d["log_"+k] = np.log1p(x)
        d["missing_"+k] = x.isna().astype(float)
    d["Tropical_flag"] = d.Biome.str.startswith("Tropical & Subtropical").astype(float)
    represented = d[LU+["Primary vegetation_Minimal use"]].sum(axis=1)>0
    d["unrepresented_LU"] = (d[LANDCAT[0]].astype(str)+" / "+d[LANDCAT[1]].astype(str)).where(~represented,"represented")
    for k in CAT:
        d[k] = d[k].astype("string").fillna("(missing)").astype("category")
    assert np.isfinite(d[TARGET]).all().all()
    return d


def folds(group, n=5):
    return list(GroupKFold(n).split(np.zeros(len(group)),groups=group))


def regimes(d):
    sbm = next(RUNS.glob("*sbm_alpha_cross_study_main"))
    parts = [pd.read_parquet(sbm/f"test_fold_{i}.parquet", columns=["SSBS","SS",TARGET[0]]).assign(fold=i)
             for i in range(1,6)]
    f = pd.concat(parts,ignore_index=True).set_index("SSBS",verify_integrity=True)
    info = pd.read_parquet(sbm/"site_info.parquet",columns=["SSBS","SS"]).set_index("SSBS",verify_integrity=True)
    assert set(info.index)==set(f.index) and (info.loc[f.index,"SS"]==f.SS).all()
    sub = d.set_index("SSBS").loc[f.index].reset_index()
    assert len(sub)==24861 and sub.SS.nunique()==445 and np.array_equal(sub.SS,f.SS)
    assert np.allclose(sub[TARGET[0]],f[TARGET[0]],atol=1e-12,rtol=0)
    means = d.groupby("SS")[["Longitude","Latitude"]].transform("mean")
    grid = np.floor(means/5).astype(int)
    blocks = grid.Longitude.astype(str)+","+grid.Latitude.astype(str)
    # Tuple-sorted integer group labels give GroupKFold a deterministic grid order.
    block_id = pd.factorize(pd.MultiIndex.from_frame(grid),sort=True)[0]
    spatial = np.zeros(len(d),int)
    for i,(_,v) in enumerate(folds(block_id),1):
        spatial[v]=i
    lookup=pd.Series(blocks.to_numpy(),index=d.SSBS)
    return [("CrossStudy_NEE2026",sub,f.fold.to_numpy(),lookup.loc[sub.SSBS].to_numpy()),
            ("SpatialBlock_Full31k",d,spatial,blocks.to_numpy())]


def group_matrix(g):
    _, idx, n = np.unique(g,return_inverse=True,return_counts=True)
    agg = sparse.csr_matrix((np.ones(len(g)),(idx,np.arange(len(g)))),shape=(len(n),len(g)))
    return idx,n,agg


def center(x,g):
    idx,n,a=group_matrix(g)
    return x-((a@x)/n.reshape((-1,)+(1,)*(x.ndim-1)))[idx]


class Encoder:
    """Dense standardized numeric inputs and train-vocabulary one-hot indicators."""
    def __init__(self,d,columns):
        columns=list(dict.fromkeys(columns))
        self.num=[k for k in columns if k not in CAT]
        self.cat=[k for k in columns if k in CAT]
        self.levels={k:sorted(set(d[k].astype(object))) for k in self.cat}
        x=d[self.num].to_numpy(dtype=float)
        self.med=d[self.num].median().fillna(0).to_numpy()
        x=np.where(np.isfinite(x),x,self.med)
        self.mu=x.mean(axis=0)
        self.sd=x.std(axis=0)
        self.sd[self.sd<1e-9]=1

    def transform(self,d):
        x=d[self.num].to_numpy(dtype=float)
        blocks=[(np.where(np.isfinite(x),x,self.med)-self.mu)/self.sd]
        for k,levels in self.levels.items():
            code=pd.Categorical(d[k],categories=levels).codes
            arr=np.zeros((len(d),len(levels)),np.float32)
            ok=code>=0
            arr[np.flatnonzero(ok),code[ok]]=1
            blocks.append(arr)
        return np.ascontiguousarray(np.column_stack(blocks),dtype=np.float32)


def basis(d,h,chans=False):
    x=d.H_nat_10km.to_numpy(); deficit=np.maximum(0,h-x)
    sig=1/(1+np.exp(-(x-h)/.05))
    b=[deficit,np.maximum(0,x-h),sig]
    interact=[x,deficit,sig,d.rescue_exp_15km,d.Tropical_flag] if chans else [
        deficit,sig,d.rescue_exp_15km,d.percolation_giant_25km]
    for k in LU:
        b.extend(d[k].to_numpy()*v for v in interact)
    return np.column_stack(b).astype(np.float32)


class BlockMoments:
    """Within scatter and sqrt(n)-weighted study means of the augmented [X,y]."""
    def __init__(self,x,y,g):
        z=np.column_stack((np.ones(len(x)),x,y)).astype(float,copy=False)
        _,self.n,a=group_matrix(g)
        self.m=(a@z)/np.sqrt(self.n[:,None])
        self.w=z.T@z-self.m.T@self.m
        self.p=z.shape[1]-(1 if y.ndim==1 else y.shape[1])
        self.N=len(z)

    def gram(self,r):
        return self.w+self.m.T@(self.m/(1+self.n[:,None]*r))


def mixed(m,j,penalty,ratio=None):
    """Profile Gaussian REML, with independent ridge priors on non-intercept slopes."""
    p=m.p
    if penalty==0:
        _,R,piv=linalg.qr(m.gram(0)[:p,:p],pivoting=True,mode="economic")
        rank=np.sum(np.abs(R.diagonal())>abs(R[0,0])*1e-10)
        use=np.sort(piv[:rank])
    else:
        use=np.arange(p)
    select=np.r_[use,p+j]
    # Limit sufficient statistics before profiling the variance ratio.
    w=m.w[np.ix_(select,select)]
    means=m.m[:,select]
    dof=m.N-(len(use) if penalty==0 else 1)
    def fit(r):
        gram=w+means.T@(means/(1+m.n[:,None]*r))
        a=gram[:-1,:-1].copy()
        a.flat[::len(a)+1] += penalty*(use!=0)
        ch=linalg.cho_factor(a,lower=True,check_finite=False)
        b=linalg.cho_solve(ch,gram[:-1,-1],check_finite=False)
        rss=max(gram[-1,-1]-gram[-1,:-1]@b,1e-14)
        obj=dof*np.log(rss/dof)+np.log1p(m.n*r).sum()+2*np.log(ch[0].diagonal()).sum()
        return obj,b,rss/dof
    if ratio is None:
        result=optimize.minimize_scalar(lambda t:fit(np.exp(t))[0],bounds=(-17,12),
                                         method="bounded",options={"xatol":1e-4})
        ratio=np.exp(result.x) if result.fun<fit(0)[0] else 0.
    _,b,var=fit(ratio)
    coef=np.zeros(p);coef[use]=b
    return coef,float(ratio),float(var)


def linpred(x,b):
    return b[0]+x@b[1:]


def peak():
    info=psutil.Process().memory_info()
    v=getattr(info,"peak_wset",info.rss)
    if v>=1_500_000_000:
        raise MemoryError(f"Peak working set {v} exceeds cap")
    return int(v)


def save_table(rows,name):
    df=pd.DataFrame(rows)
    assert not df.isna().any().any() and np.isfinite(df.select_dtypes("number")).all().all(),name
    df.to_csv(TABLE/name,index=False)
    return df


def write_json(obj,name):
    (TABLE/name).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
