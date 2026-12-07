"""Double-nested teachers, disjoint stopping studies and assessment-fold NNLS."""
from suite_common import *
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupShuffleSplit
sys.path.insert(0, str(ROOT / "scripts/_vendor"))
import lightgbm as lgb

def study_stop(d, seed):
    i,s=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(d,groups=d.SS))
    assert set(d.SS.iloc[i]).isdisjoint(d.SS.iloc[s])
    return i,s

def neuro(fit,stop,assess,j,full_lu,seed):
    import torch
    from torch import nn
    from torch.nn import functional as F
    net=original_symbols(["ResBlock","FactorizedNeuralCHANS","RSOnlyMicroFoundationNet","study_grouped_loss"],
                         dict(torch=torch,nn=nn,F=F))
    torch.set_num_threads(6)
    torch.manual_seed(seed)
    valid=pd.concat([stop,assess],ignore_index=True)
    def encode(nums,cats=()):
        enc=ref.FoldEncoder(fit,nums,cats)
        return enc.transform(fit), enc.transform(valid)
    pool=encode(common.ENV[2:]+common.RAW+common.KERN+(common.PROTO if j==2 else []),
                ["Biome","Realm","Study_common_taxon"]+(common.PROTO_CAT if j==2 else []))
    chans=encode(common.LU+common.CHANS+["Tropical_flag","H_nat_10km","H_crop_10km","percolation_giant_25km","wc_nat_150m","wc_crop_150m"],common.LANDCAT+["unrepresented_LU"] if full_lu else [])
    micro=ref.build_micro_tensor(fit,valid)
    gate=encode(common.RAW+common.KERN)
    y=fit[T[j]].to_numpy()
    g=pd.factorize(fit.SS)[0]
    ystop=stop[T[j]].to_numpy()
    stop_g=stop.SS.to_numpy()
    ty=torch.tensor(y,dtype=torch.float32)
    tg=torch.as_tensor(g)
    study_rows=[np.flatnonzero(g==k) for k in range(g.max()+1)]
    vp,vw=y.var(),common.center(y,g).var()
    preds=[]; receipt=[]
    for mode,blocks in [("FactorizedNeuralCHANS",[pool,micro,chans,gate]),("RSOnly",[gate,micro])]:
        t0=time.perf_counter()
        torch.manual_seed(seed)
        rand=np.random.default_rng(seed)
        architecture=net.FactorizedNeuralCHANS if mode=="FactorizedNeuralCHANS" else net.RSOnlyMicroFoundationNet
        model=architecture(*[a.shape[1] for a,_ in blocks],hidden=128,dropout=.30)
        xs=[torch.from_numpy(a) for a,_ in blocks]
        vs=[torch.from_numpy(b) for _,b in blocks]
        with torch.no_grad(): model.b0.fill_(y.mean())
        opt=torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.04)
        epochs=55 if mode=="FactorizedNeuralCHANS" else 50
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=1e-5)
        best=float("inf")
        for epoch in range(epochs):
            model.train()
            perm=rand.permutation(len(study_rows))
            for start in range(0,len(perm),24):
                idx=np.concatenate([study_rows[k] for k in perm[start:start+24]])
                opt.zero_grad(set_to_none=True)
                p,phi,*_=model(*(x[idx] for x in xs))
                loss=net.study_grouped_loss(p,ty[idx],tg[idx],vp,vw,phi=phi)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2)
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                pred=model(*(v[:len(stop)] for v in vs))[0].numpy()
            loss=selection_loss(ystop,pred,stop_g)
            if loss<best-1e-5:
                best,best_epoch=loss,epoch
                state={k:v.detach().clone() for k,v in model.state_dict().items()}
            elif epoch-best_epoch >= (12 if mode=="FactorizedNeuralCHANS" else 10):
                break
        model.load_state_dict(state)
        with torch.no_grad():
            preds.append(model(*(v[len(stop):] for v in vs))[0].numpy())
        receipt.append(dict(model=mode,seconds=time.perf_counter()-t0,epochs=epoch+1,best_epoch=best_epoch+1))
    return preds, receipt

def selection_loss(y,p,g):
    e=y-p
    return (e**2).mean(axis=0)/np.maximum(y.var(axis=0),1e-8)+1.5*(common.center(e,g)**2).mean(axis=0)/np.maximum(common.center(y,g).var(axis=0),1e-8)

def ridge_select(x,y,g,stop_x,stop_y,stop_g,assess_x):
    # Compute all candidate coefficients before one batched stopping-set prediction.
    x=np.asarray(x,dtype=float)
    mu=x.mean(0); ym=y.mean()
    xc=x-mu; yc=y-ym
    xw=common.center(x,g); yw=common.center(y,g)
    pooled=xc.T@xc; within=xw.T@xw
    xy=xc.T@yc; wxy=xw.T@yw
    configs=[]; betas=[]
    for lam in (0.,1.,3.,8.):
        gram=pooled+lam*within
        rhs=xy+lam*wxy
        for alpha in (10.,50.,250.,1200.,5000.,20000.):
            mat=gram.copy()
            mat.flat[::len(mat)+1]+=alpha
            betas.append(linalg.solve(mat,rhs,assume_a="pos",check_finite=False))
            configs.append((alpha,lam))
    B=np.stack(betas,axis=1)
    intercept=ym-mu@B
    val=stop_x@B+intercept
    err=stop_y[:,None]-val
    scores=(err**2).mean(0)/max(stop_y.var(),1e-8)+1.5*(common.center(err,stop_g)**2).mean(0)/max(common.center(stop_y,stop_g).var(),1e-8)
    k=scores.argmin()
    return assess_x@B[:,k]+intercept[k],configs[k]

def tree_predict(x,y,xs,ys,xv,leaves,seed):
    model=lgb.LGBMRegressor(n_estimators=500,learning_rate=.03,num_leaves=leaves,max_depth=5,
        min_child_samples=80,subsample=.8,subsample_freq=1,colsample_bytree=.6,reg_alpha=2.,
        reg_lambda=10. if leaves==15 else 12.,random_state=seed,deterministic=True,
        force_col_wise=True,device_type="cpu",n_jobs=6,verbosity=-1)
    model.fit(x,y, eval_set=[(xs,ys)],callbacks=[lgb.early_stopping(30,verbose=False)])
    return model.booster_.predict(xv,num_threads=6),model.best_iteration_

def teachers(fit,stop,assessment,targets,full_lu,seed,use_neural):
    # Neither feature fitting nor model selection needs assessment labels.
    assert set(fit.SS).isdisjoint(stop.SS) and set(assessment.SS).isdisjoint(set(fit.SS)|set(stop.SS))
    valid=pd.concat([stop.drop(columns=T),assessment.drop(columns=T,errors="ignore")],ignore_index=True)
    fg,sg=fit.SS.to_numpy(),stop.SS.to_numpy()
    ns=len(stop)
    aef,params=ref.build_aef_probe_matrix(fit)
    # Fold-local implementation of the reference transform, without its data-dependent scale cap.
    u=valid[ref.AEF_10M].to_numpy(float); v=valid[ref.AEF_150M].to_numpy(float)
    raw=np.column_stack((u,v,u-v,valid[ref.AEF_GEOM]))
    av=((np.where(np.isfinite(raw),raw,params["med"])-params["mu"])/params["sd"]).astype("float32")
    del raw,u,v
    pc=[]; pcv=[]
    for sl,n in [(slice(0,64),24),(slice(128,192),12)]:
        p=PCA(n_components=n,svd_solver="full").fit(aef[:,sl])
        pc.append(p.transform(aef[:,sl])); pcv.append(p.transform(av[:,sl]))
    phys=ref.FoldEncoder(fit,ref.STRUCT_10M)
    ph,pv=phys.transform(fit),phys.transform(valid)
    out=[]; receipts={}
    for j in targets:
        y,ys=fit[T[j]].to_numpy(),stop[T[j]].to_numpy()
        cols=list(dict.fromkeys(common.LU+common.ENV+common.RAW+common.KERN+common.CHANS+["Tropical_flag"]+(common.PROTO if j==2 else [])))
        cats=common.CTX+(common.LANDCAT+["unrepresented_LU"] if full_lu else [])+(common.PROTO_CAT if j==2 else [])
        enc=ref.FoldEncoder(fit,cols,cats)
        xx,xv=enc.transform(fit),enc.transform(valid)
        base,c0=ridge_select(xx,y,fg,xv[:ns],ys,sg,xv[ns:])
        # Match the archived GBDT feature order, including protocol and one-hot terms.
        cut=len(cols)-(len(common.PROTO) if j==2 else 0)
        x1=np.column_stack((xx[:,:cut],ph,xx[:,cut:]))
        v1=np.column_stack((xv[:,:cut],pv,xv[:,cut:]))
        r1,c1=ridge_select(x1,y,fg,v1[:ns],ys,sg,v1[ns:])
        t1,it1=tree_predict(x1,y,v1[:ns],ys,v1[ns:],15,seed)
        a,c2=ridge_select(aef,y,fg,av[:ns],ys,sg,av[ns:])
        x3=np.column_stack([x1,aef[:,192:],*pc]); v3=np.column_stack([v1,av[:,192:],*pcv])
        t3,it3=tree_predict(x3,y,v3[:ns],ys,v3[ns:],23,seed)
        pred=[base,r1,t1,a,t3]
        receipt=dict(ridge_alpha_lam=[c0,c1,c2], tree_best_iterations=[it1,it3])
        if use_neural:
            neural,receipt["neural"]=neuro(fit,stop,assessment,j,full_lu,seed)
            pred.extend(neural)
        out.append(np.column_stack(pred));receipts[T[j]]=receipt
    return np.stack(out,axis=1),receipts

def final_ridges(train,test,targets,full_lu,choices):
    """Use the entire outer training fold after stopping-set hyperparameter selection."""
    a,pars=ref.build_aef_probe_matrix(train)
    u=test[ref.AEF_10M].to_numpy(float);v=test[ref.AEF_150M].to_numpy(float)
    raw=np.column_stack((u,v,u-v,test[ref.AEF_GEOM]))
    av=((np.where(np.isfinite(raw),raw,pars["med"])-pars["mu"])/pars["sd"]).astype("float32")
    def predict(x,xv,y,g,alpha,lam):
        x=x.astype(float); mu=x.mean(0); ym=y.mean()
        xc=x-mu; xw=common.center(x,g)
        gram=xc.T@xc+lam*(xw.T@xw)
        gram.flat[::len(gram)+1]+=alpha
        rhs=xc.T@(y-ym)+lam*(xw.T@common.center(y,g))
        beta=linalg.solve(gram,rhs,assume_a="pos",check_finite=False)
        return xv@beta+(ym-mu@beta)
    for j in targets:
        proto=common.PROTO if j==2 else []
        base=common.LU+common.ENV+common.RAW+common.KERN+common.CHANS+["Tropical_flag"]
        cats=common.CTX+(common.LANDCAT+["unrepresented_LU"] if full_lu else [])+(common.PROTO_CAT if j==2 else [])
        y=train[T[j]].to_numpy(); g=train.SS.to_numpy()
        config=choices[T[j]]["ridge_alpha_lam"]
        preds=[]
        for i,features in enumerate([base+proto,base+ref.STRUCT_10M+proto]):
            enc=ref.FoldEncoder(train,list(dict.fromkeys(features)),cats)
            preds.append(predict(enc.transform(train),enc.transform(test),y,g,*config[i]))
        preds.append(predict(a,av,y,g,*config[2]))
        yield preds

def outer(d,f,name,targets,neural=False):
    train=d.loc[d.fold.ne(f)].reset_index(drop=True)
    test=d.loc[d.fold.eq(f)].drop(columns=T)
    use_neural=neural and name==CROSS
    assert set(train.SS).isdisjoint(test.SS)
    groups=train.SS.to_numpy()
    oof=np.full((len(train),len(targets),7 if use_neural else 5),np.nan)
    receipts=[]
    def fit_split(tr,va,seed):
        fi,st=study_stop(tr,seed)
        p,choices=teachers(tr.iloc[fi],tr.iloc[st],va,targets,name!=CROSS,seed,use_neural)
        receipts.append(dict(seed=seed,fit_studies=tr.iloc[fi].SS.nunique(),stop_studies=tr.iloc[st].SS.nunique(),
             assess_studies=va.SS.nunique(),fit_sites=len(fi),stop_sites=len(st),assess_sites=len(va),choices=choices))
        return p
    for k,(tr,va) in enumerate(GroupKFold(5).split(train,groups=groups)):
        oof[va]=fit_split(train.iloc[tr],train.iloc[va].drop(columns=T),100*f+k)
    assert np.isfinite(oof).all()
    external=fit_split(train,test,100*f+5)
    for m,preds in enumerate(final_ridges(train,test,targets,name!=CROSS,receipts[-1]["choices"])):
        for ix,pred in zip((0,1,3),preds):external[:,m,ix]=pred
    receipts[-1]["final_ridge_refit_sites"]=len(train)
    result=pd.DataFrame({"SSBS":test.SSBS,"fold":f}).reset_index(drop=True)
    fusion={}
    for m,j in enumerate(targets):
        y=train[T[j]].to_numpy()
        fusion[T[j]]={}
        for label,indices in [(STRICT[1],[1,2]),(STRICT[4],list(range(oof.shape[2])))]:
            raw=oof[:,m,:][:,indices]; val=external[:,m,:][:,indices]
            pred,b,w,lam=ref.fit_nnls_fusion(raw,y,groups,val)
            result[T[j]+"__"+label]=pred
            fusion[T[j]][label]=dict(lam=lam,intercept=b,weights=w.tolist())
        for label,c in [(STRICT[0],0),(STRICT[2],3),(STRICT[3],4)]+([("FactorizedNeuralCHANS",5),("RSOnly",6)] if use_neural else []):
            result[T[j]+"__"+label]=external[:,m,c]
    assert np.isfinite(result.drop(columns="SSBS")).all().all()
    return result,dict(partitions=receipts,calibration=fusion)

def pilot():
    d=aligned(master(),CROSS)
    tr=d[d.fold!=1].reset_index(drop=True)
    ti,va=next(GroupKFold(5).split(tr,groups=tr.SS))
    fit,stop=study_stop(tr.iloc[ti],100)
    _,receipt=neuro(tr.iloc[ti].iloc[fit],tr.iloc[ti].iloc[stop],tr.iloc[va].drop(columns=T),0,False,100)
    seconds=sum(r["seconds"] for r in receipt)
    return dict(seed=100,architecture_runs=receipt,paired_fits_required=5*6*3,
                estimated_serial_seconds=seconds*90,threads_per_fit=6,
                optimistic_28_core_seconds=seconds*90*6/28,
                include=seconds*90*6/28<=300)


