"""Outer-fold scoring only. No function in this module participates in model fitting."""
from benchmark_common import *
from scipy import stats


def study_scores(q,target,col):
    rows=[]
    for ss,d in q.groupby("SS",sort=True):
        y=d[target].to_numpy();p=d[col].to_numpy();n=len(y)
        a=y-y.mean();b=p-p.mean()
        def ties(x):
            counts=np.unique(x,return_counts=True)[1]
            return int((counts*(counts-1)//2).sum())
        pairs=n*(n-1)//2
        ty,tp=ties(y),ties(p);eligible=pairs-ty
        tau=stats.kendalltau(y,p).statistic if eligible and tp<pairs else 0.
        balance=round(tau*np.sqrt(float(eligible)*(pairs-tp)))
        order=np.lexsort((p,y))
        cuts=np.r_[True,(np.diff(y[order])!=0)|(np.diff(p[order])!=0),True]
        counts=np.diff(np.flatnonzero(cuts))
        jointly_tied=int((counts*(counts-1)//2).sum())
        correct=(pairs-ty-tp+jointly_tied+balance)//2
        rho=stats.spearmanr(y,p).statistic if n>=10 and eligible and tp<pairs else None
        rows.append([ss,d.fold.iloc[0],n,y.sum(),y@y,(y-p)@(y-p),abs(y-p).sum(),
                     a@a,(a-b)@(a-b),eligible,correct,rho])
    return pd.DataFrame(rows,columns=["SS","fold","n","ys","y2","sse","ae","wss",
                        "wsse","pairs","correct","rho"]).set_index("SS")


def measures(d,s,y,p):
    v=s.sum(numeric_only=True)
    return dict(pooled_R2=1-v.sse/(v.y2-v.ys**2/v.n),
        pooled_Spearman=stats.spearmanr(d[y],d[p]).statistic,pooled_MAE=v.ae/v.n,
        pooled_RMSE=np.sqrt(v.sse/v.n),within_study_R2=1-v.wsse/v.wss,
        within_study_rho_mean=s.rho.mean(),within_study_rho_median=s.rho.median(),
        within_study_pair_concordance=v.correct/v.pairs)


def evaluate(regime,q,run,summary,fold_rows,paired):
    for tar in TARGET:
        scores={}
        for col in q:
            if not col.startswith(tar+"__"):continue
            model=col.split("__")[1]
            if not (model.startswith(("B1","B2","B3","B4","B5","Nystrom"))) or model.startswith(("B5_intercept","B5_weight")):continue
            s=study_scores(q,tar,col);scores[model]=s
            base=dict(regime=regime,target=tar,model=model)
            foldmetrics=[]
            for i in range(1,6):
                part=s.loc[s.fold==i]
                row=measures(q[q.fold==i],part,tar,col);foldmetrics.append(row)
                fold_rows.append(dict(**base,fold=i,n_sites=int(part.n.sum()),n_studies=len(part),
                    n_rho_studies=int(part.rho.count()),study_overlap=run[str(i)]["study_overlap"],
                    spatial_block_overlap=run[str(i)]["spatial_block_overlap"],**row))
            item=dict(**base,n_sites=len(q),n_studies=len(s),n_rho_studies=int(s.rho.count()),
                      **measures(q,s,tar,col))
            for metric in foldmetrics[0]:
                values=[r[metric] for r in foldmetrics]
                item[metric+"_fold_mean"]=np.mean(values)
                item[metric+"_fold_sd"]=np.std(values,ddof=1)
            summary.append(item)
        key=next(k for k in scores if k.startswith("B5_Theory"))
        s=scores[key]
        rng=np.random.default_rng(42)
        boot=rng.multinomial(len(s),np.full(len(s),1/len(s)),size=2000).astype(float)
        for k,other in scores.items():
            if not k.startswith(("B1_","B2_Static","B3_Naive","B4_Metacommunity","Nystrom_")):continue
            assert s.index.equals(other.index)
            for metric,col in [("pooled_R2","sse"),("within_study_R2","wsse")]:
                diff=other[col].to_numpy()-s[col].to_numpy()
                if metric=="pooled_R2":
                    den=s.y2.sum()-s.ys.sum()**2/s.n.sum()
                    bden=boot@s.y2-(boot@s.ys)**2/(boot@s.n)
                else:den=s.wss.sum();bden=boot@s.wss
                lo,hi=np.quantile((boot@diff)/bden,[.025,.975])
                p=stats.wilcoxon(diff/s.n,method="approx").pvalue if np.any(diff) else 1.
                paired.append(dict(regime=regime,target=tar,model=key,comparator=k,
                    metric=metric,B5_minus_comparator=diff.sum()/den,ci_low=lo,ci_high=hi,
                    wilcoxon_p=p,wilcoxon_unit="paired per-study mean squared error",
                    study_resamples=2000,n_studies=len(s),same_training_folds=k!="Nystrom_BTM"))


def artifact_diagnostic(d):
    out={"interpretation":"Descriptive in-sample variance fractions. Study size and the presence of a primary-minimal reference are nuisance proxies. Associations do not identify causal denominator effects."}
    for regime,q,_,_ in regimes(d):
        grp=q.groupby("SS")
        summaries=grp[TARGET].mean()
        design=np.column_stack((np.ones(len(summaries)),np.log1p(grp.size()),
                                grp["Primary vegetation_Minimal use"].max()))
        rec={}
        for j,tar in enumerate(TARGET):
            y=summaries[tar].to_numpy()
            fit=design@np.linalg.lstsq(design,y,rcond=None)[0]
            item={"between_study_mean_R2_n_ref":1-np.sum((y-fit)**2)/np.sum((y-y.mean())**2)}
            ids=pd.Index(summaries.index).get_indexer(q.SS)
            def site_r2(x):
                yy=q[tar].to_numpy();xx=x[ids]
                return 1-np.sum((yy-xx@np.linalg.lstsq(xx,yy,rcond=None)[0])**2)/np.sum((yy-yy.mean())**2)
            item["site_R2_n_ref"]=site_r2(design)
            denominator=("Study_max_Geometric_mean_abundance" if j==0 else "Study_max_Species_richness")
            den=np.log1p(grp[denominator].first().to_numpy())
            item["site_R2_log_study_max_only"]=site_r2(np.column_stack((design[:,0],den)))
            item["site_R2_n_ref_plus_log_study_max"]=site_r2(np.column_stack((design,den)))
            item["log_study_max_R2_n_ref"]=1-np.sum((den-design@np.linalg.lstsq(design,den,rcond=None)[0])**2)/np.sum((den-den.mean())**2)
            rec[tar]=item
        out[regime]=rec
    return out


def markdown(df):
    names=list(df.columns)
    lines=["| "+" | ".join(names)+" |","|"+"|".join("---" for _ in names)+"|"]
    for row in df.itertuples(index=False,name=None):
        lines.append("| "+" | ".join(f"{v:.5g}" if isinstance(v,(float,np.floating)) else str(v) for v in row)+" |")
    return "\n".join(lines)


def annotate_sources(frame):
    result=frame.copy()
    result["same_training_folds"]=result.model!="Nystrom_BTM"
    result["prediction_source"]=np.select(
        [result.model=="Nystrom_BTM",result.model.str.startswith("Nystrom_"),result.model=="B5_strict"],
        ["published native folds; equal-weight mean over taxon rows per site",
         "published; exact SBM folds","same B5 fit; covariate-matched comparator is B2_strict"],
        default="new outer-fold fit")
    return result


def published_alignment():
    """Keep native BTM response/folds available alongside the harmonized site comparison."""
    q=pd.read_parquet(PRED/"oof_predictions_CrossStudy_NEE2026.parquet",
                      columns=["SSBS","SS","fold",TARGET[0],"published_BTM_taxon_rows"])
    items=[]
    for model in ["SBM","BRM","BTM"]:
        root=next(RUNS.glob("*"+model.lower()+"_alpha_cross_study_main"))/"key_output"
        raw=pd.concat([pd.read_parquet(root/f"test_predictions_fold_{i}.parquet",
            columns=["SSBS","Observed","Predicted"]).assign(native_fold=i) for i in range(1,6)])
        data=raw.merge(q,on="SSBS",validate="many_to_one").rename(columns={"fold":"sbm_fold","native_fold":"fold"})
        scopes=[("archive_native_rows",data)]
        if model=="BTM":scopes.append(("single_row_all_species_sites",data[data.published_BTM_taxon_rows==1]))
        for scope,d in scopes:
            if scope=="single_row_all_species_sites":assert np.allclose(d.Observed,d[TARGET[0]])
            st=study_scores(d,"Observed","Predicted")
            entry=dict(model=model,scope=scope,n_rows=len(d),n_sites=d.SSBS.nunique(),
                n_studies=len(st),site_fold_disagreements=d.loc[d.fold!=d.sbm_fold,"SSBS"].nunique(),
                n_rho_studies=int(st.rho.count()),**measures(d,st,"Observed","Predicted"))
            fm=pd.DataFrame([measures(d[d.fold==i],st[st.fold==i],"Observed","Predicted") for i in range(1,6)])
            for metric in fm:
                entry[metric+"_fold_mean"]=fm[metric].mean()
                entry[metric+"_fold_sd"]=fm[metric].std()
            items.append(entry)
    return save_table(items,"published_prediction_alignment.csv")


def report(s,p):
    native=published_alignment()
    body="## Benchmark\n\n"+markdown(s[["regime","target","model","pooled_R2","pooled_Spearman",
        "pooled_MAE","pooled_RMSE","within_study_R2","within_study_rho_mean","within_study_rho_median","within_study_pair_concordance"]])
    body+="\n\n## Paired study comparisons\n\n"+markdown(p[["regime","target","comparator","metric","B5_minus_comparator",
            "ci_low","ci_high","wilcoxon_p","same_training_folds"]])
    body+="\n\nBTM uses native taxon-specific predictions averaged per site and different study folds. Its metrics use the common all-species outcome and SBM test-site partitions. Wilcoxon tests compare paired per-study MSE. Bootstrap intervals quantify site-weighted R² differences by resampling studies.\n"
    body+="\n## Published predictions on their original outcomes and folds\n\n"+markdown(native[[
        "model","scope","n_rows","n_sites","site_fold_disagreements","pooled_R2","within_study_R2"]])+"\n"
    (TABLE/"benchmark_results.md").write_text(body,encoding="utf-8")
    print(body.encode("ascii","backslashreplace").decode(),flush=True)
