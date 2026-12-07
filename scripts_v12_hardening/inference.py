"""Study-cluster inference. Statistics are recomputed for each resample."""
from suite_common import *
from functools import lru_cache

@lru_cache(maxsize=5)
def weights(n,reps=2000,seed=20261207):
    return np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=reps)

def ratio(x,y):
    return float(x/y) if abs(y)>1e-12 else None

def corr(x,y):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    if len(x)<2 or min(x.std(),y.std())<=1e-10: return None
    return float(np.corrcoef(x,y)[0,1])

def ci(values):
    x=np.asarray(values)
    ok=np.isfinite(x)
    return ([float(v) for v in np.quantile(x[ok],[.025,.975])] if ok.any() else [None,None])+[int(ok.sum())]

def interval_ratio(num,den):
    out=np.full(len(den),np.nan)
    return ci(np.divide(num,den,out=out,where=den>1e-12))

def wilcox(x,alt="two-sided"):
    if len(x)<2: return None
    return float(stats.wilcoxon(x,alternative=alt,method="approx").pvalue) if np.any(x) else 1.

def decomposition(d,t,c):
    a=d[["SS",t,c]].dropna()
    if a.empty: return dict(n_sites=0,n_studies=0)
    z=a[[t,c]].to_numpy(dtype=float)
    y,p=z.T
    yw,pw=common.center(z,a.SS).T
    ys,ps=a.groupby("SS",observed=True)[[t,c]].mean().to_numpy().T
    def r2(y,p):
        den=np.sum((y-y.mean())**2)
        return 1-np.sum((y-p)**2)/den if den>1e-12 else None
    return dict(n_sites=len(z),n_studies=len(ys),pooled_R2=r2(y,p),between_study_R2=r2(ys,ps),
                within_study_R2=r2(yw,pw),within_study_r=corr(yw,pw))

def local_r(d,t,c):
    a=d[["SS",t,c]].dropna()
    if len(a)==0:return None,0,0
    return corr(*common.center(a[[t,c]].to_numpy(dtype=float),a.SS).T),len(a),a.SS.nunique()

def paired_delta(d,t,c,b):
    a=d[["SS",t,c,b]].dropna()
    if a.empty:return dict(delta=None,ci_low=None,ci_high=None,valid_draws=0,n_sites=0,n_studies=0)
    g=pd.factorize(a.SS,sort=True)[0]
    y,p,q=common.center(a[[t,c,b]].to_numpy(float),g).T
    num=np.bincount(g,weights=(y-q)**2-(y-p)**2)
    den=np.bincount(g,weights=y*y)
    w=weights(len(num))
    lo,hi,count=interval_ratio(w@num,w@den)
    return dict(delta=ratio(num.sum(),den.sum()),ci_low=lo,ci_high=hi,valid_draws=count,n_sites=len(a),n_studies=len(num))

def rank_bootstrap(d,t,cols):
    """Frequency-weighted midranks exactly match reranking duplicate clusters."""
    a=d[["SS",t,*cols]].dropna()
    if a.empty:return [(None,None,None,0) for _ in cols]
    g=pd.factorize(a.SS,sort=True)[0]
    groups=weights(g.max()+1)
    codes=[np.unique(a[c].to_numpy(),return_inverse=True)[1] for c in [t,*cols]]
    counts=[k.max()+1 for k in codes]
    def midrank(code,count,w):
        n=np.bincount(code,weights=w,minlength=count)
        return (n.cumsum()-.5*n)[code]-.5*w.sum()
    draws=np.full((len(groups),len(cols)),np.nan)
    for i,draw in enumerate(groups):
        w=draw[g].astype(float)
        yr=midrank(codes[0],counts[0],w); wy=w*yr
        den=(wy*yr).sum()
        for j,(code,count) in enumerate(zip(codes[1:],counts[1:])):
            pr=midrank(code,count,w)
            v=den*np.sum(w*pr*pr)
            if v>0:draws[i,j]=(wy*pr).sum()/np.sqrt(v)
    return [(corr(stats.rankdata(a[t]),stats.rankdata(a[c])),*ci(draws[:,j])) for j,c in enumerate(cols)]

def archived_metrics(s):
    a=s.sum(numeric_only=True)
    return dict(pooled_R2=1-a.sse/(a.y2-a.ys**2/a.n),within_study_R2=1-a.wsse/a.wss,
                within_study_rho_mean=s.rho.mean(),pair_concordance_halfcredit=a.correct_half/a.pairs)

def comparison(s,b):
    assert s.index.equals(b.index)
    w=weights(len(s))
    def summarize(x,den,bootden,diff):
        val=ratio(x.sum(),den)
        lo,hi,n=interval_ratio(w@x,bootden)
        return dict(delta=val,ci_low=lo,ci_high=hi,bootstrap_valid=n,wilcoxon_p=wilcox(diff))
    res={}
    for metric,col in [("pooled_R2","sse"),("within_study_R2","wsse")]:
        x=(b[col]-s[col]).to_numpy()
        den=s.wss.sum() if col=="wsse" else s.y2.sum()-s.ys.sum()**2/s.n.sum()
        bd=w@s.wss if col=="wsse" else w@s.y2-(w@s.ys)**2/(w@s.n)
        res[metric]=summarize(x,den,bd,x/s.n)
    ok=s.rho.notna()&b.rho.notna()
    x=(s.rho-b.rho)[ok].to_numpy()
    if len(x):
        lo,hi,k=ci(weights(len(x))@x/len(x))
        res["within_study_rho_mean"]=dict(delta=x.mean(),ci_low=lo,ci_high=hi,bootstrap_valid=k,wilcoxon_p=wilcox(x))
    x=(s.correct_half-b.correct_half).to_numpy()
    ok=s.pairs>0
    res["pair_concordance_halfcredit"]=summarize(x,s.pairs.sum(),w@s.pairs,x[ok]/s.pairs[ok])
    return res

def score_panel(d,name,version,models,baseline,also=()):
    rows=[]
    for t in T:
        scores={}
        for label,suffix in models.items():
            c=t+"__"+suffix
            row=dict(regime=name,version=version,target=t,model=label,source_model=suffix,record="model")
            if c not in d:
                rows.append(dict(**row,status="unavailable in prediction archive",n_sites=0))
                continue
            sub=d[["SS","fold",t,c]].dropna()
            s=ref.study_scores(sub,t,c);scores[label]=s
            rows.append(dict(**row,status="estimated",n_sites=len(sub),n_studies=len(s),rho_studies=s.rho.count(),**archived_metrics(s)))
        m="M5"
        for label in [baseline,*also]:
            row=dict(regime=name,version=version,target=t,model=m,comparator=label,record="paired_difference")
            if label not in scores:
                rows.append(dict(**row,status="unavailable in prediction archive",n_sites=0))
                continue
            for metric,result in comparison(scores[m],scores[label]).items():
                rows.append(dict(**row,status="estimated",n_sites=scores[m].n.sum(),n_studies=len(scores[m]),metric=metric,**result))
    return rows

def save(rows,index):
    frame=pd.DataFrame(rows)
    for c in frame.select_dtypes(include="number"):
        assert not np.isinf(frame[c].to_numpy(float)).any(),c
    frame.to_csv(TABLES[index],index=False,na_rep="NA",float_format="%.16g")
    return frame

