"""Freeze the reference two-slope FE scan on training studies and score held-out contrasts."""
from inference import *
GRID=np.arange(10,81,5)/100
VARS=["wc_nat_500m","wc_nat_150m","H_nat_10km"]
def sufficient(d,v):
    x=d[v].to_numpy(float)
    g,n,agg=common.group_matrix(d.SS)
    xw=common.center(x,g)
    hi=common.center(np.maximum(x[:,None]-GRID,0),g)
    y=common.center(d[T].to_numpy(float),g)
    return dict(xx=agg@(xw*xw),xh=agg@(xw[:,None]*hi),hh=agg@(hi*hi),
                xy=agg@(xw[:,None]*y),hy=np.stack([agg@(hi*y[:,j,None]) for j in range(3)],axis=-1))

def fit_scan(s,w):
    # Frisch-Waugh residualization gives all grid SSEs up to the same constant.
    xx=w@s["xx"]; xh=w@s["xh"]; hh=w@s["hh"]; xy=w@s["xy"]
    hy=np.tensordot(w,s["hy"],axes=(0,0))
    resid=hy-xh[:,None]*xy/xx
    var=hh-xh*xh/xx
    assert np.min(var)>0
    best=np.argmax(resid**2/var[:,None],axis=0)
    gamma=resid[best,np.arange(3)]/var[best]
    below=(xy-xh[best]*gamma)/xx
    return GRID[best],below,below+gamma,xy/xx

def frozen_reversal(sub,v,t,h):
    # Evaluate the original study-FE land-use x habitat interaction on held-out
    # tropical studies with the cut already fixed. Check estimability in each fold.
    sub=sub[sub.Tropical_flag==1]
    lu=sub.Predominant_land_use.astype(str); intensity=sub.Use_intensity.astype(str)
    levels=["Primary_Minimal","Cropland_Minimal","Cropland_Light","Cropland_Intense","Pasture_Minimal","Pasture_Intense","Other"]
    state=np.full(len(sub),"Other",dtype=object)
    for label in levels[:-1]:
        group,usage=label.split("_")
        state[(lu==("Primary vegetation" if group=="Primary" else group)) & (intensity==(usage+" use"))]=label
    cat=np.column_stack([state==k for k in levels[1:]]).astype(float)
    above=(sub[v].to_numpy()>=h).astype(float)
    ctl=common.Encoder(sub,common.CORE[2:]).transform(sub)
    design=np.column_stack((ctl,cat,above,cat*above[:,None]))
    X=common.center(design,sub.SS);y=common.center(sub[t].to_numpy(),sub.SS)
    pinv=np.linalg.pinv(X,rcond=1e-10)
    beta=pinv@y; proj=pinv@X
    res={"tropical_sites":len(sub),"tropical_studies":sub.SS.nunique()}
    idx1=ctl.shape[1];idx3=idx1+2
    indices={}
    for z,label in [(0,"below"),(1,"above")]:
        vec=np.eye(X.shape[1])
        expansion=vec[idx1]+z*vec[idx1+cat.shape[1]+1]
        intense=vec[idx3]+z*vec[idx3+cat.shape[1]+1]-expansion
        for effect,a in [("expansion",expansion),("intensification",intense)]:
            res[label+"_"+effect]=float(a@beta) if np.allclose(a@proj,a,atol=1e-7) else None
        e,i=res[label+"_expansion"],res[label+"_intensification"]
        indices[label]=abs(i)-abs(e) if e is not None and i is not None else None
        res[label+"_abs_intensification_minus_abs_expansion"]=indices[label]
    a,b=indices.values()
    res["above_minus_below_reversal_shift"]=b-a if a is not None and b is not None else None
    res["sign_reversal"]=bool(a*b<0) if a is not None and b is not None else None
    res["reversal_status"]=("both habitat contrasts estimable" if a is not None and b is not None
                            else "at least one contrast outside held-out design row space")
    if a is not None and b is not None:
        res["dominance_below_to_above"]=("expansion" if a<0 else "intensification" if a>0 else "tie") + " to " + (
            "expansion" if b<0 else "intensification" if b>0 else "tie")
    return res

def thresholds(d,panels):
    full_ci={}; rows=[]
    for v in VARS[:2]:
        sub=d.dropna(subset=[v,*T])
        assert len(sub)==31091
        s=sufficient(sub,v); g=len(s["xx"])
        res=np.array([fit_scan(s,w)[0] for w in weights(g,500,42)])
        full=fit_scan(s,np.ones(g))[0]
        for j,t in enumerate(T):
            limits=np.quantile(res[:,j],[.025,.975],method="inverted_cdf")
            counts={str(h):int((res[:,j]==h).sum()) for h in GRID}
            full_ci[v,t]=dict(full_sites=len(sub),full_studies=g,full_H_star=full[j],
                              H_star_ci_low=limits[0],H_star_ci_high=limits[1],threshold_bootstrap_reps=500,
                              H_bootstrap_histogram=json.dumps(counts))
    for regime,panel in panels.items():
        for v in VARS:
            q=panel[["SS","fold",v,*T,"Tropical_flag","Predominant_land_use","Use_intensity",*common.CORE[2:]]].dropna(subset=[v,*T]).reset_index(drop=True)
            p=np.zeros((len(q),3,2)); folds={t:[] for t in T}
            for f in range(1,6):
                tr=q[q.fold!=f];va=q[q.fold==f]; assert set(tr.SS).isdisjoint(va.SS)
                summ=sufficient(tr,v)
                hs,bs,above,lin=fit_scan(summ,np.ones(len(summ["xx"])))
                for j,t in enumerate(T):
                    x=va[v].to_numpy(float); h=hs[j]
                    pp=bs[j]*np.minimum(x-h,0)+above[j]*np.maximum(x-h,0)
                    p[va.index,j,:]=np.column_stack([pp,lin[j]*x])
                    item=dict(fold=f,H=h,beta_below=bs[j],beta_above=above[j],beta_lin=lin[j],
                              slope_ratio_below_above=ratio(bs[j],above[j]),train_sites=len(tr),test_sites=len(va))
                    folds[t].append(item)
                    y,p1,p0=common.center(np.column_stack([va[t],pp,lin[j]*x]),va.SS).T
                    rows.append(dict(regime=regime,predictor=v,target=t,record="frozen_fold",**item,
                                within_MSE_hinge=np.mean((y-p1)**2),within_MSE_linear=np.mean((y-p0)**2),
                                **frozen_reversal(va,v,t,h)))
            for j,t in enumerate(T):
                a=q[["SS",t]].assign(hinge=p[:,j,0],linear=p[:,j,1])
                g=pd.factorize(a.SS,sort=True)[0]
                y,p1,p0=common.center(a[[t,"hinge","linear"]].to_numpy(),g).T
                hse=(y-p1)**2;lse=(y-p0)**2
                by_study=np.bincount(g,weights=lse-hse)/np.bincount(g)
                gain=paired_delta(a,t,"hinge","linear")
                rows.append(dict(regime=regime,predictor=v,target=t,record="OOF",n_sites=len(a),n_studies=len(by_study),
                           within_MSE_hinge=hse.mean(),within_MSE_linear=lse.mean(),
                           within_R2_hinge_OOF=1-hse.sum()/(y@y),within_R2_linear_OOF=1-lse.sum()/(y@y),
                           Delta_within_R2_OOF=gain["delta"],delta_ci_low=gain["ci_low"],delta_ci_high=gain["ci_high"],
                           bootstrap_valid=gain["valid_draws"],wilcoxon_p_one_sided=wilcox(by_study,"greater"),
                           wilcoxon_p_two_sided=wilcox(by_study),
                           selected_H_by_fold=json.dumps([r["H"] for r in folds[t]]),
                           slope_ratio_by_fold=json.dumps([r["slope_ratio_below_above"] for r in folds[t]]),
                           **full_ci.get((v,t),{})))
    return save(rows,4)

