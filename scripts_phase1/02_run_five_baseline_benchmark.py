"""Study-disjoint and geographic OOF benchmark. Run with Python and CPU LightGBM."""
import sys
sys.dont_write_bytecode=True
from benchmark_common import *
sys.path.insert(0,str(ROOT/"scripts/_vendor"))
from lightgbm import LGBMRegressor, early_stopping
from scipy import stats
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import gc
import time
import warnings
warnings.filterwarnings("ignore",message="X does not have valid feature names")

B1="B1_GLOBIO_PREDICTS_LMM"
B2="B2_StaticLocal_GBDT"
B3="B3_NaiveBuffer_GBDT"
B4="B4_Metacommunity_RescueKernel"
B5="B5_TheoryFactorized_CHANS_Distillation"
PEN=[4.,64.]


def local(protocol,full):
    return LU+ENV+CTX+(LANDCAT if full else [])+(PROTO+PROTO_CAT if protocol else [])


def tree(shallow=False,n=400,pool=False):
    return LGBMRegressor(n_estimators=n,learning_rate=.03,num_leaves=7 if pool else (15 if shallow else 31),
        max_depth=3 if pool else (4 if shallow else -1),min_child_samples=15 if pool else (80 if shallow else 60),
        subsample=.8,subsample_freq=1,colsample_bytree=.8,reg_alpha=1.,reg_lambda=5.,
        device_type="cpu",random_state=42,deterministic=True,force_col_wise=True,n_jobs=2,
        verbosity=-1)


def encode(t,v,cols):
    enc=Encoder(t,cols)
    return enc.transform(t),enc.transform(v)


def b1fit(t,v,y,full):
    x,z=encode(t,v,LU+CORE+(["unrepresented_LU"] if full else []))
    m=BlockMoments(x,y,t.SS)
    fits=[mixed(m,j,0.) for j in range(y.shape[1])]
    return np.column_stack([linpred(z,b) for b,_,_ in fits]),fits


def scaled_basis(t,v,h,chans=False):
    x=basis(t,h,chans);z=basis(v,h,chans)
    mu=x.mean(axis=0,dtype=float).astype(np.float32)
    sd=x.std(axis=0,dtype=float).astype(np.float32);sd[sd<1e-7]=1
    return (x-mu)/sd,(z-mu)/sd


def select_mech(t,y,cols,full):
    """Tune H and ridge jointly. Inner candidate GLS uses training-only pilot REML."""
    loss=np.zeros((len(HGRID),len(PEN),y.shape[1]))
    for tr,va in folds(t.SS,3):
        a,b=t.iloc[tr],t.iloc[va];yt=y[tr]
        _,fits=b1fit(a,b,yt,full)
        x,z=encode(a,b,cols+KERN)
        # Compute cross-products for the common design and all hinge bases just once.
        bases=[scaled_basis(a,b,h) for h in HGRID]
        tx=np.column_stack([x]+[u for u,_ in bases])
        m=BlockMoments(tx,yt,a.SS);del tx
        width=bases[0][0].shape[1]
        for j,(_,ratio,_) in enumerate(fits):
            gram=m.gram(ratio)
            for k,(_,vb) in enumerate(bases):
                off=x.shape[1]+1+k*width
                ix=np.r_[np.arange(x.shape[1]+1),np.arange(off,off+width)]
                rhs=gram[ix,m.p+j]
                for u,pen in enumerate(PEN):
                    lhs=gram[np.ix_(ix,ix)].copy()
                    lhs.flat[::len(lhs)+1]+=np.r_[0.,np.full(len(ix)-1,pen)]
                    coef=linalg.solve(lhs,rhs,assume_a="pos",check_finite=False)
                    pred=linpred(z,coef[:1+x.shape[1]])+vb@coef[1+x.shape[1]:]
                    loss[k,u,j]+=np.square(y[va,j]-pred).sum()
    return [(HGRID[k],PEN[u]) for k,u in
            [np.unravel_index(np.argmin(loss[:,:,j]),loss.shape[:2]) for j in range(y.shape[1])]]


def blend_teacher(x,y,v,pool=False):
    ridge=Ridge(alpha=12. if pool else 64.,solver="cholesky").fit(x,y)
    gb=tree(True,n=90 if pool else 75,pool=pool).fit(x,y)
    def predict(z):
        return .5*(ridge.predict(z)+gb.predict(z))
    return predict(v), predict


def pool_predict(t,v,y,protocol):
    cols=ENV[2:]+["Biome","Realm","Study_common_taxon"]+(PROTO+PROTO_CAT if protocol else [])
    x,z=encode(t,v,cols)
    idx,n,agg=group_matrix(t.SS)
    sx=(agg@x)/n[:,None];sy=(agg@y)/n[:,None]
    # Training rows are studies. Fractional one-hot columns represent study mixtures.
    regions=t.groupby("SS",sort=True,observed=True).Ecoregion.agg(lambda s:s.astype(object).mode().iloc[0]).to_numpy()
    validation_regions=v.Ecoregion.astype(object).to_numpy()
    def eb(tr,levels,j):
        tab=pd.DataFrame({"e":regions[tr],"y":sy[tr,j]}).groupby("e").y.agg(["sum","size"])
        mu=sy[tr,j].mean()
        return pd.Series(levels).map((tab["sum"]+10*mu)/(tab["size"]+10)).fillna(mu).to_numpy()
    out=[]
    splits=folds(np.arange(len(n)))
    for j in range(y.shape[1]):
        oof=np.zeros(len(n))
        for tr,va in splits:
            oof[va]=eb(tr,regions[va],j)
        ez=eb(np.arange(len(n)),validation_regions,j)
        out.append(blend_teacher(np.column_stack((sx,oof)),sy[:,j],np.column_stack((z,ez)),True)[0])
    return np.column_stack(out)


def components(t,v,y,protocol,full):
    cols=local(protocol,full)
    choices=select_mech(t,y,cols,full)
    pool=pool_predict(t,v,y,protocol)
    mx,mz=encode(t,v,cols+KERN)
    rx,rz=encode(t,v,KERN+RAW)
    cx,cz=encode(t,v,LU+(LANDCAT if full else [])+CHANS)
    yw=center(y,t.SS)
    out=np.empty((len(v),y.shape[1],4));out[:,:,0]=pool
    audit=[]
    for j,(h,pen) in enumerate(choices):
        bx,bz=scaled_basis(t,v,h)
        m=BlockMoments(np.column_stack((mx,bx)),y[:,j],t.SS)
        coef,r,e=mixed(m,0,pen)
        out[:,j,3]=linpred(np.column_stack((mz,bz)),coef)
        # The rescue teacher uses only the three phase terms, with no land use inputs.
        xt=np.column_stack((rx,bx[:,:3]))
        out[:,j,1],teacher=blend_teacher(xt,yw[:,j],np.column_stack((rz,bz[:,:3])))
        rem=yw[:,j]-center(teacher(xt),t.SS)
        q,w=scaled_basis(t,v,h,True)
        out[:,j,2]=blend_teacher(np.column_stack((cx,q)),rem,np.column_stack((cz,w)))[0]
        audit.append(dict(H=h,ridge=pen,sigma_e2=e,sigma_u2=r*e))
    return out,audit


def fusion(x,y,g,lam):
    mu=x.mean(0); ym=y.mean()
    design=x-mu; target=y-ym
    if lam:
        design=np.vstack((design,np.sqrt(lam)*center(x,g)))
        target=np.r_[target,np.sqrt(lam)*center(y,g)]
    # Penalize relative to component scale, keeping weights nonnegative.
    scale=np.maximum(x.std(0),1e-6)
    design=np.vstack((design,np.diag(scale*np.sqrt(.001*len(y)))))
    w=optimize.nnls(design,np.r_[target,np.zeros(x.shape[1])])[0]
    return ym-mu@w,w


def meta_weights(oof,y,g,splits):
    # Two-way calibration/validation within each untouched inner holdout.
    # Its teachers have seen neither side, including during breakpoint selection.
    scores=np.zeros(2)
    for _,v in splits:
        for a,b in folds(g[v],2):
            tr,va=v[a],v[b]
            for k,lam in enumerate([0.,1.]):
                intercept,w=fusion(oof[tr],y[tr],g[tr],lam)
                err=y[va]-intercept-oof[va]@w
                scores[k]+=np.mean(err**2)/np.var(y[va])+np.mean(center(err,g[va])**2)/np.var(center(y[va],g[va]))
    k=int(scores.argmin())
    return *fusion(oof,y,g,float(k)),k


def static_features(t,v,cols,strict,h):
    x,z=encode(t,v,cols)
    if strict:
        b,c=scaled_basis(t,v,h);e,f=scaled_basis(t,v,h,True)
        x=np.column_stack((x,b,e));z=np.column_stack((z,c,f))
    return x,z


def static(t,v,y,cols,strict,choice,inner_choice):
    tr,va=folds(t.SS)[0]
    # Thresholds for early stopping come from the training side of this split.
    x,z=static_features(t.iloc[tr],t.iloc[va],cols,strict,inner_choice)
    gb=tree().fit(x,y[tr],eval_set=[(z,y[va])],callbacks=[early_stopping(30,verbose=False)])
    n=max(1,gb.best_iteration_)
    del x,z,gb
    x,z=static_features(t,v,cols,strict,choice)
    return tree(n=n).fit(x,y).predict(z),n


def run_fold(t,v,full):
    # No held-out outcome, group, coordinates or normalizer is available to a model.
    y=t[TARGET].to_numpy();g=t.SS.to_numpy()
    drop=["SS","SSBS",*TARGET,"Species_richness","Study_max_Species_richness",
          "Study_max_Geometric_mean_abundance","Longitude","Latitude"]
    v=v.drop(columns=drop)
    first,fit=b1fit(t,v,y,full)
    out={f"{tar}__{B1}":first[:,j] for j,tar in enumerate(TARGET)}
    audit={"B1":[dict(sigma_u2=r*e,sigma_e2=e) for _,r,e in fit]}
    splits=folds(g)
    for protocol in (False,True):
        # Both designs are fit for every response, including scaled-target protocol ablations.
        oof=np.empty((len(t),3,4))
        for i,(a,b) in enumerate(splits):
            oof[b],spec=components(t.iloc[a],t.iloc[b].drop(columns=drop),y[a],protocol,full)
            if i==0: first_spec=spec
        pred,spec=components(t,v,y,protocol,full)
        for j,tar in enumerate(TARGET):
            main=protocol==(j==2); suffix="" if main else ("_with_protocol" if protocol else "_no_protocol")
            intercept,w,obj=meta_weights(oof[:,j,:],y[:,j],g,splits)
            fused=intercept+pred[:,j,:]@w
            def put(k,val):out[tar+"__"+k]=val
            put(B5 if main else "B5"+suffix,fused)
            put(B4 if main else "B4"+suffix,pred[:,j,3])
            details=dict(**spec[j],intercept=intercept,weights=w.tolist(),within_loss_weight=obj)
            if main:
                put("B5_strict",fused)
                for k,sgn,name in [(0,1,"Phi_pool"),(1,1,"Psi_rescue"),(2,-1,"Omega_chans")]:
                    put(name,sgn*pred[:,j,k])
                put("B5_intercept",np.full(len(v),intercept))
                for k,name in enumerate(["pool","rescue","chans","mech"]):
                    put("B5_weight_"+name,np.full(len(v),w[k]))
            cols=local(protocol,full)
            models=[(B2 if main else "B2"+suffix,cols,False),(B3 if main else "B3"+suffix,cols+RAW,False)]
            if main:
                models.append(("B2_strict",cols+RAW+KERN+CHANS+["Tropical_flag","Ecoregion"],True))
            for name,features,strict in models:
                p,n=static(t,v,y[:,j],features,strict,spec[j]["H"],first_spec[j]["H"])
                put(name,p);details[name+"_trees"]=n
            audit[tar+suffix]=details
    return pd.DataFrame(out,index=v.index),audit


def published(q):
    audit={}
    for model in ("SBM","BRM","BTM"):
        path=next(RUNS.glob("*"+model.lower()+"_alpha_cross_study_main"))
        rows=pd.concat([pd.read_parquet(path/"key_output"/f"test_predictions_fold_{i}.parquet").assign(fold=i) for i in range(1,6)])
        grp=rows.groupby("SSBS",sort=False)
        assert grp.fold.nunique().max()==1 and set(q.SSBS)==set(rows.SSBS)
        align=grp.agg(pred=("Predicted","mean"),fold=("fold","first"),n=("Observed","size")).loc[q.SSBS]
        expected=q.set_index("SSBS").loc[rows.SSBS,TARGET[0]]
        mismatches=int((~np.isclose(rows.Observed,expected)).sum())
        diff=int((align.fold.to_numpy()!=q.fold).sum())
        if model!="BTM":assert diff==mismatches==0
        q[TARGET[0]+"__Nystrom_"+model]=align.pred.to_numpy()
        q["published_"+model+"_fold"]=align.fold.to_numpy()
        if model=="BTM":q["published_BTM_taxon_rows"]=align.n.to_numpy()
        assert q.groupby("SS")["published_"+model+"_fold"].nunique().max()==1
        audit[model]=dict(raw_rows=len(rows),site_fold_disagreements=diff,
            source_observations_different_from_all_species=mismatches,
            multirow_sites=int((align.n>1).sum()),site_aggregation="arithmetic mean of supplied predictions")
    return audit


def main():
    from benchmark_metrics import evaluate, artifact_diagnostic, report, annotate_sources
    TABLE.mkdir(exist_ok=True,parents=True);PRED.mkdir(exist_ok=True,parents=True)
    d=load(); log={}; paired=[];summary=[];metrics=[]
    for regime,frame,f,blocks in regimes(d):
        full=regime.startswith("Spatial")
        q=frame[["SSBS","SS",*TARGET]].copy();q["fold"]=f;q["spatial_block"]=blocks
        run={}
        for i in range(1,6):
            t=frame.loc[f!=i];v=frame.loc[f==i]
            so=len(set(t.SS)&set(v.SS));bo=len(set(blocks[f!=i])&set(blocks[f==i]))
            assert so==0 and (not full or bo==0)
            start=time.monotonic();print(regime,"fold",i,"started",flush=True)
            p,spec=run_fold(t,v,full)
            assert np.isfinite(p).all().all()
            if i==1:q=pd.concat((q,p.reindex(q.index)),axis=1)
            else:q.loc[v.index,p.columns]=p
            run[str(i)]=dict(study_overlap=so,spatial_block_overlap=bo,n_train=len(t),n_test=len(v),fits=spec)
            del p;gc.collect()
            print(regime,i,round(time.monotonic()-start,1),"seconds",peak(),"peak bytes",flush=True)
        if not full: run["published"]=published(q)
        assert not q.isna().any().any() and np.isfinite(q.select_dtypes("number")).all().all()
        q.to_parquet(PRED/f"oof_predictions_{regime}.parquet",index=False)
        evaluate(regime,q,run,summary,metrics,paired)
        log[regime]=run
    s=save_table(annotate_sources(pd.DataFrame(summary)),"five_baseline_benchmark_summary.csv")
    save_table(annotate_sources(pd.DataFrame(metrics)),"five_baseline_fold_metrics.csv")
    p=save_table(paired,"paired_significance_tests.csv")
    write_json(dict(regimes=log,peak_working_set_bytes=peak(),random_state=42,
        strict_matching="B2_strict receives the union of B5 raw site covariates and both interaction bases. B5_strict is the identical B5 fit.",
        pool_inference="Study-mean training design, applied to each held-out site's own environmental/protocol inputs.",
        missing_handling="Negative area treated as missing. Signed edge distances use sign(x)*log1p(abs(x))."),
        "benchmark_fold_audit.json")
    write_json(artifact_diagnostic(d),"study_max_artifact_diagnostic.json")
    report(s,p)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
