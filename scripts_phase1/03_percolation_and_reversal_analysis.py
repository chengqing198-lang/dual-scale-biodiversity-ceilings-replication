"""Full-cohort descriptive inference. No result from this script enters the benchmark."""
import sys
import os
sys.dont_write_bytecode=True
os.environ["MKL_CBWR"]="COMPATIBLE"
os.environ["MKL_DYNAMIC"]="FALSE"
from benchmark_common import *
from benchmark_metrics import markdown
from scipy import stats
from threadpoolctl import threadpool_limits

H=np.arange(5,76)/100
CONTROLS=CORE[2:]
HERB=["Primary_Minimal","Cropland_Minimal","Cropland_Light","Cropland_Intense",
      "Pasture_Minimal","Pasture_Intense","Other"]
CURVE=["Primary_Minimal","Secondary_All","Cropland_Minimal","Cropland_Intense","Urban","Other"]
METHODS=["study_FE","random_intercept"]


def empirical(d):
    h=d.H_nat_25km.to_numpy()
    assert h.min()>=0 and h.max()<=1+1e-10
    bins=np.minimum((h*20).astype(int),19)
    rows=[]
    for i in range(20):
        part=d.iloc[np.flatnonzero(bins==i)]
        for col in ["percolation_giant_25km","percolation_cohesion_25km","edge_density_25km"]:
            x=part[col];mu=x.mean()
            score=(x-mu).groupby(part.SS).sum().to_numpy()
            g=len(score); se=np.sqrt(g/(g-1)*(score@score))/len(x)
            c=stats.t.ppf(.975,g-1)*se
            rows.append(dict(h_low=i/20,h_high=(i+1)/20,h_mean=part.H_nat_25km.mean(),
                metric=col,n_sites=len(x),n_studies=g,mean=mu,cluster_se=se,ci_low=mu-c,ci_high=mu+c))
    a=save_table(rows,"percolation_curve_bins.csv")
    v=a[a.metric=="percolation_giant_25km"]
    k=int(np.argmax(np.diff(v["mean"])/np.diff(v.h_mean)))
    return dict(criterion="Steepest adjacent-bin change in observed mean giant-component fraction",
                lower_mean_H=float(v.iloc[k].h_mean),upper_mean_H=float(v.iloc[k+1].h_mean),
                separating_boundary=float(v.iloc[k].h_high))


def scatter(z,agg,n):
    """Study sufficient statistics, W within and B between. W+B is the raw cross-product."""
    p=z.shape[1]
    m=(agg@z)/np.sqrt(n[:,None])
    between=m[:,:,None]*m[:,None,:]
    raw=np.empty_like(between)
    for k in range(p):
        raw[:,k,:]=agg@(z[:,k,None]*z)
    return raw-between,between


def profile_fit(w,b,n,method,reml=True):
    """Profile the variance ratio with the exact study-block covariance inverse."""
    N=int(n.sum());ws=w.sum(0)
    if method=="study_FE":
        total=ws;ratio=0.
    else:
        def solve(r,only_obj=True):
            total=ws+np.einsum("g,gij->ij",1/(1+n*r),b)
            x=total[:-1,:-1];rhs=total[:-1,-1]
            coef=linalg.solve(x,rhs,assume_a="pos",check_finite=False)
            rss=total[-1,-1]-rhs@coef
            df=N-(len(x) if reml else 0)
            score=df*np.log(rss/df)+np.log1p(n*r).sum()
            if reml:score+=np.linalg.slogdet(x)[1]
            return score if only_obj else total
        res=optimize.minimize_scalar(lambda u:solve(np.exp(u)),bounds=(-18,13),method="bounded",
                                     options={"xatol":1e-6})
        ratio=np.exp(res.x) if res.fun<solve(0) else 0.
        total=solve(ratio,False)
    a=total[:-1,:-1];rhs=total[:-1,-1]
    inv=linalg.inv(a,check_finite=False)
    coef=inv@rhs
    rss=total[-1,-1]-rhs@coef
    ll=-.5*(N*(np.log(2*np.pi*rss/N)+1)+(0 if method=="study_FE" else np.log1p(n*ratio).sum()))
    moments=w if method=="study_FE" else w+b/(1+n[:,None,None]*ratio)
    sc=moments[:,:-1,-1]-moments[:,:-1,:-1]@coef
    infl=sc@inv.T
    rank=len(a)+(len(n) if method=="study_FE" else 0)
    correction=len(n)/(len(n)-1)*(N-1)/(N-rank)
    return coef,infl,correction,rss,ll,ratio


class Scan:
    def __init__(self,d,var):
        x=d[var].to_numpy()
        self.g,self.n,agg=group_matrix(d.SS)
        ctrl=Encoder(d,CONTROLS).transform(d).astype(float)
        z=np.column_stack((np.ones(len(d)),ctrl,x,d[TARGET]))
        self.p=z.shape[1]-3;self.d=z.shape[1]
        sw,sb=scatter(z,agg,self.n)
        hinge=np.maximum(0,x[:,None]-H)
        u=(agg@hinge)/np.sqrt(self.n[:,None]);m=(agg@z)/np.sqrt(self.n[:,None])
        bh=np.concatenate((u[:,:,None]*m[:,None,:],(u*u)[:,:,None]),axis=2)
        raw=np.empty_like(bh)
        for k in range(self.d):raw[:,:,k]=agg@(hinge*z[:,k,None])
        raw[:,:,-1]=agg@(hinge*hinge)
        self.w=np.column_stack((sw.reshape(len(m),-1),(raw-bh).reshape(len(m),-1)))
        self.b=np.column_stack((sb.reshape(len(m),-1),bh.reshape(len(m),-1)))
        self.sizes,self.size_id=np.unique(self.n,return_inverse=True)
        self.size_groups=sparse.csr_matrix((np.ones(len(m)),(self.size_id,np.arange(len(m)))),
                                          shape=(len(self.sizes),len(m)))

    def unpack(self,packed):
        d=self.d
        return packed[...,:d*d].reshape((*packed.shape[:-1],d,d)),packed[...,d*d:].reshape((*packed.shape[:-1],len(H),d+1))

    def single(self,j,k,method):
        ix=np.r_[np.arange(int(method=="study_FE"),self.p),self.p+j]
        def extract(packed):
            fix,hinge=self.unpack(packed);p=len(ix);a=np.empty((len(fix),p+1,p+1))
            a[:,:p,:p]=fix[:,ix,:][:,:,ix]
            a[:,-1,:p]=a[:,:p,-1]=hinge[:,k,ix];a[:,-1,-1]=hinge[:,k,-1]
            order=np.r_[np.arange(p-1),p,p-1]
            return a[:,order,:][:,:,order]
        return profile_fit(extract(self.w),extract(self.b),self.n,method,reml=False)

    def all_rss(self,packed,j,fe):
        fix,b=self.unpack(packed);idx=np.arange(int(fe),self.p)
        a=fix[np.ix_(idx,idx)];y=self.p+j;rhs=fix[idx,y]
        inv=linalg.cho_factor(a,check_finite=False)
        coef=linalg.cho_solve(inv,rhs,check_finite=False)
        bx=b[:,idx].copy()
        direction=linalg.cho_solve(inv,bx.T,check_finite=False).T
        partial_xy=b[:,y]-bx@coef
        partial_xx=b[:,-1]-np.einsum("ij,ij->i",direction,bx)
        return fix[y,y]-rhs@coef-partial_xy**2/partial_xx

    def bootstrap(self):
        # Resampling a study twice creates two independent study intercepts.
        # Jointly minimizing over H and variance ratio is equivalent to profiling
        # the ratio per H then taking the best H. Evaluate the lower envelope over H.
        rng=np.random.default_rng(42);g=len(self.n)
        hboots=np.zeros((500,3,2))
        for rep in range(500):
            weights=rng.multinomial(g,np.ones(g)/g)
            w=weights@self.w
            b=self.size_groups@(self.b*weights[:,None])
            freq=np.bincount(self.size_id,weights=weights,minlength=len(self.sizes))
            N=weights@self.n
            for j in range(3):
                hboots[rep,j,0]=H[self.all_rss(w,j,True).argmin()]
                def prof(r):
                    rss=self.all_rss(w+(1/(1+self.sizes*r))@b,j,False)
                    k=int(rss.argmin())
                    return N*np.log(rss[k]/N)+freq@np.log1p(self.sizes*r),k
                grid=np.arange(-17.,14.,2.)
                v=[prof(np.exp(u))[0] for u in grid]
                candidates=[prof(0),prof(np.exp(grid[0])),prof(np.exp(grid[-1]))]
                for k in range(1,len(grid)-1):
                    if v[k]<=v[k-1] and v[k]<=v[k+1]:
                        opt=optimize.minimize_scalar(lambda u:prof(np.exp(u))[0],
                            bounds=(grid[k-1],grid[k+1]),method="bounded",options={"xatol":1e-5})
                        candidates.append(prof(np.exp(opt.x)))
                hboots[rep,j,1]=H[min(candidates)[1]]
        return hboots


def threshold_scan(d):
    rows=[];summ=[]
    for var in ["H_nat_10km","rescue_exp_15km"]:
        print("Profiling and bootstrapping",var,flush=True)
        scan=Scan(d,var);boots=scan.bootstrap()
        for j,tar in enumerate(TARGET):
            for im,method in enumerate(METHODS):
                part=[]
                for k,h in enumerate(H):
                    b,score,c,rss,ll,r=scan.single(j,k,method)
                    low,delta=b[-2:]; high=low+delta
                    se=np.sqrt(c*np.sum(np.column_stack((score[:,-2],score[:,-2]+score[:,-1],score[:,-1]))**2,axis=0))
                    part.append(dict(target=tar,predictor=var,method=method,H=h,beta_low=low,beta_high=high,
                        Delta_beta=-delta,se_low=se[0],se_high=se[1],se_Delta_beta=se[2],
                        SSE=rss,SSE_definition="within residual SS" if im==0 else "GLS whitened residual SS",
                        profile_loglik=ll,variance_ratio=r,n_sites=len(d),n_studies=len(scan.n)))
                best=max(part,key=lambda v:v["profile_loglik"])
                lo,hi=np.quantile(boots[:,j,im],[.025,.975],method="inverted_cdf")
                for v in part:v.update(best_H=best["H"],H_ci_low=lo,H_ci_high=hi,bootstrap_reps=500)
                rows.extend(part);summ.append(best.copy())
    save_table(rows,"biodiversity_threshold_scan.csv")
    return summ


class ContrastFit:
    """FE with site-weighted mean study intercept; GLS with REML variance components."""
    def __init__(self,x,y,g,method):
        idx,n,agg=group_matrix(g);self.df=len(n)-1;self.method=method
        self.mean=x.mean(0)
        z=x-self.mean if method=="study_FE" else np.column_stack((np.ones(len(x)),x))
        zm=center(z,g) if method=="study_FE" else z
        _,R,piv=linalg.qr(zm,mode="economic",pivoting=True)
        rank=np.sum(abs(R.diagonal())>max(abs(R[0,0]),1.)*1e-9)
        self.keep=np.sort(piv[:rank])
        # Non-estimable differences must never acquire a numerical placeholder.
        self.map=linalg.lstsq(zm[:,self.keep],zm,cond=1e-10)[0]
        w,b=scatter(np.column_stack((z[:,self.keep],y)),agg,n)
        beta,inf,c,_,_,_=profile_fit(w,b,n,method,reml=True)
        if method=="study_FE":
            residual=y-y.mean()-z[:,self.keep]@beta
            self.beta=np.r_[y.mean(),beta]
            inf=np.column_stack(((agg@residual)/len(y),inf))
        else:self.beta=beta
        self.cov=(inf.T@inf)*c

    def vector(self,raw,level=0):
        if self.method=="study_FE":
            x=raw-level*self.mean
        else:x=np.r_[level,raw]
        small=x[self.keep]
        if not np.allclose(small@self.map,x,atol=1e-7):return None
        return np.r_[level,small] if self.method=="study_FE" else small

    def estimate(self,v):
        b=float(v@self.beta);se=float(np.sqrt(max(0.,v@self.cov@v)))
        c=stats.t.ppf(.975,self.df)*se
        p=float(2*stats.t.sf(abs(b)/se,self.df)) if se>0 else float(b==0)
        return dict(estimate=b,cluster_se=se,ci_low=b-c,ci_high=b+c,wald_p=p)


def states(d,curve=False):
    land=d.Predominant_land_use.astype(object);use=d.Use_intensity.astype(object)
    s=np.full(len(d),"Other",dtype=object)
    s[(land=="Primary vegetation")&(use=="Minimal use")]="Primary_Minimal"
    for lu in ("Cropland","Pasture"):
        for level in ("Minimal","Light","Intense"):
            key=lu+"_"+level
            if key in (CURVE if curve else HERB):
                s[(land==lu)&(use==level+" use")]=key
    if curve:
        s[land.str.contains("secondary",case=False)]="Secondary_All"
        s[land=="Urban"]="Urban"
    return s


def design(d,state,levels,habitat):
    cats=np.column_stack([state==v for v in levels[1:]]).astype(float)
    ctrl=Encoder(d,CONTROLS).transform(d).astype(float)
    def generate(c,h,control):
        inter=(c[:,:,None]*h[:,None,:]).reshape(len(c),-1)
        return np.column_stack((control,c,h,inter))
    x=generate(cats,habitat,ctrl)
    def at(key,h):
        c=np.array([[float(key==v) for v in levels[1:]]])
        return generate(c,np.asarray(h).reshape(1,-1),np.zeros((1,ctrl.shape[1])))[0]
    return x,at


def reversal(d):
    rows=[];omitted=[]
    settings=[("threshold",t) for t in [.2,.25,.3,.4,.5]]+[("continuous",0.)]
    for stratum,sub in [("All",d),("Tropical",d[d.Tropical_flag==1]),("Non-tropical",d[d.Tropical_flag==0])]:
        print("Land use contrasts",stratum,flush=True)
        h=sub.H_nat_10km.to_numpy();state=states(sub)
        for shape,cut in settings:
            habitat=(h>=cut).astype(float) if shape=="threshold" else h
            levels=[("below",0.),("above",1.)] if shape=="threshold" else [("H=0.20",.2),("H=0.50",.5)]
            x,at=design(sub,state,HERB,habitat[:,None])
            for j,tar in enumerate(TARGET):
                for method in METHODS:
                    fit=ContrastFit(x,sub[tar].to_numpy(),sub.SS,method)
                    for land in ("Cropland","Pasture"):
                        base=dict(target=tar,stratum=stratum,method=method,land_use=land,
                            interaction=shape,H_cut=f"{cut:.2f}" if shape=="threshold" else "continuous",
                            n_sites=len(sub),n_studies=sub.SS.nunique())
                        severity=[]
                        for label,val in levels:
                            raw=[at(name,[val]) for name in ["Primary_Minimal",land+"_Minimal",land+"_Intense"]]
                            vectors=[fit.vector(raw[a]-raw[b]) for a,b in [(1,0),(2,1),(2,0)]]
                            for effect,vec in zip(["expansion","intensification","total_intensive"],vectors):
                                fields=dict(**base,habitat=label,effect=effect)
                                if vec is None:omitted.append(fields);continue
                                rows.append(dict(**fields,**fit.estimate(vec)))
                            ex,inc=vectors[:2]
                            if ex is not None and inc is not None:
                                v=np.sign(inc@fit.beta)*inc-np.sign(ex@fit.beta)*ex
                                rows.append(dict(**base,habitat=label,effect="reversal_index",**fit.estimate(v)))
                                severity.append(v)
                            else:omitted.append(dict(**base,habitat=label,effect="reversal_index"))
                        fields=dict(**base,habitat="upper_minus_lower",effect="reversal_shift")
                        if len(severity)==2:rows.append(dict(**fields,**fit.estimate(severity[1]-severity[0])))
                        else:omitted.append(fields)
                        if shape=="continuous":
                            for effect,a,b in [("expansion_change_per_unit_H",land+"_Minimal","Primary_Minimal"),
                                    ("intensification_change_per_unit_H",land+"_Intense",land+"_Minimal")]:
                                v=fit.vector(at(a,[1])-at(b,[1])-at(a,[0])+at(b,[0]))
                                fields=dict(**base,habitat="slope",effect=effect)
                                if v is None:omitted.append(fields)
                                else:rows.append(dict(**fields,**fit.estimate(v)))
    df=save_table(rows,"cropland_intensification_vs_expansion.csv")
    return df,omitted


def smooth(d):
    edges=np.array([0,.2,.35,.55,.75,1.]);knots=(edges[:-1]+edges[1:])/2
    state=states(d,True);h=d.H_nat_10km.to_numpy()
    # Connected piecewise-linear land-use curves, flat outside the outer midpoints.
    eye=np.eye(len(knots))
    def hats(vals):
        return np.column_stack([np.interp(vals,knots,e) for e in eye[1:]])
    x,at=design(d,state,CURVE,hats(h));rows=[];omitted=[]
    for tar in TARGET:
        for method in METHODS:
            fit=ContrastFit(x,d[tar].to_numpy(),d.SS,method)
            for k,mid in enumerate(knots):
                v=hats([mid])[0]
                for lu in CURVE[:-1]:
                    ids=(state==lu)&(h>=edges[k])&((h<edges[k+1]) if k<4 else (h<=1+1e-9))
                    base=dict(target=tar,method=method,land_use=lu,h_low=edges[k],h_high=edges[k+1],
                              h_mid=mid,n_sites=int(ids.sum()),n_studies=d.loc[ids,"SS"].nunique())
                    for effect,raw,level in [("adjusted_level",at(lu,v),1),
                            ("effect_vs_primary_minimal",at(lu,v)-at("Primary_Minimal",v),0)]:
                        u=fit.vector(raw,level)
                        if u is None:omitted.append(dict(**base,effect=effect))
                        else:rows.append(dict(**base,effect=effect,**fit.estimate(u)))
    save_table(rows,"landuse_by_hnat_bins.csv")
    return omitted


def main():
    TABLE.mkdir(exist_ok=True,parents=True);d=load()
    emp=empirical(d);best=threshold_scan(d);rev,omitted=reversal(d);omitted+=smooth(d)
    fields=["target","predictor","method","H","H_ci_low","H_ci_high","beta_low","beta_high","Delta_beta"]
    summary=dict(n_sites=len(d),n_studies=d.SS.nunique(),landscape_transition=emp,
        threshold_estimates=[{k:r[k] for k in fields} for r in best],
        reversal_shifts=rev.loc[rev.effect=="reversal_shift",[
            "target","stratum","method","land_use","interaction","H_cut","estimate",
            "cluster_se","ci_low","ci_high","wald_p"]].to_dict(orient="records"),
        controls=CONTROLS,threshold_bootstrap="500 whole-study resamples; variance ratio re-estimated by ML for each random-intercept replicate.",
        tropical_definition="Biome names beginning Tropical & Subtropical",
        reversal_inference="REML for random intercepts; CR1 cluster sandwich, t(G-1) Wald tests, signed-gradient delta method for absolute-value differences. Pointwise unadjusted intervals.",
        continuous_comparison="H=.50 versus H=.20; continuous slope contrasts also reported.",
        nonestimable_reason="Requested contrast is outside the row space of the observed regression design.",
        nonestimable_contrasts=omitted,peak_working_set_bytes=peak())
    write_json(summary,"percolation_reversal_summary.json")
    a=rev[(rev.stratum=="All")&(rev.land_use=="Cropland")]
    compact=a.pivot(index=["target","method","H_cut"],columns=["effect","habitat"],values="estimate")
    printcols=[("expansion","below"),("intensification","below"),("expansion","above"),("intensification","above"),("reversal_shift","upper_minus_lower")]
    compact=compact.loc[compact.index.get_level_values("H_cut")!="continuous",printcols]
    compact.columns=["expansion_below","intensification_below","expansion_above","intensification_above","shift"]
    compact=compact.join(a[a.effect=="reversal_shift"].set_index(["target","method","H_cut"])[["wald_p"]]).reset_index()
    body="## Biodiversity breakpoints\n\n"+markdown(pd.DataFrame(best)[fields])
    body+="\n\n## Cropland contrasts by habitat threshold\n\n"+markdown(compact)
    body+="\n\n## Reversal shifts by stratum and land use\n\n"+markdown(rev[rev.effect=="reversal_shift"][
        ["target","stratum","method","land_use","H_cut","estimate","ci_low","ci_high","wald_p"]])
    (TABLE/"percolation_reversal_results.md").write_text(body+"\n",encoding="utf-8")
    print(body,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
