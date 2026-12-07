"""Independent visit reconstruction, timing strata and outer-training-only shortcut probes."""
from inference import *
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

PROBES=["Canopy_150m_Ridge","Focal_64D_Ridge","BiomeCentered_Focal_64D_Ridge"]
class Crosscheck:
    def __init__(self):
        self.reference=json.loads((AUDIT/"line9_10_diagnostics_summary.json").read_text(encoding="utf8"))
        self.diffs={}
    def compare(self,path,value):
        expected=self.reference
        for key in path:expected=expected[key]
        if value is None or expected is None:
            assert expected is None and value is None,(path,value,expected)
            return
        diff=np.max(np.abs(np.asarray(value,dtype=float)-np.asarray(expected,dtype=float)))
        self.diffs["/".join(map(str,path))]=float(diff)
        assert diff<1e-5,(path,diff,value,expected)

def biotime():
    b=pd.read_parquet(PHASE/"data/biotime2_external_cohort.parquet")
    keys=["STUDY_ID","lat5","lon5"]
    raw=pd.read_parquet(RAW_VISITS,columns=["STUDY_ID","LATITUDE","LONGITUDE","YEAR"])
    raw["lat5"]=raw.LATITUDE.round(5);raw["lon5"]=raw.LONGITUDE.round(5)
    annual=b[["SSBS",*keys]].merge(raw[[*keys,"YEAR"]].drop_duplicates(),on=keys,validate="1:m")
    assert not annual.duplicated(["SSBS","YEAR"]).any()
    m=annual.groupby("SSBS").YEAR.agg(first_year="min",last_year="max",rebuilt_mean="mean",visits="size")
    b=b.join(m,on="SSBS",validate="1:1")
    assert b.visits.eq(b.n_years).all() and b.last_year.eq(b.max_year).all() and np.allclose(b.rebuilt_mean,b.mean_year,rtol=0,atol=1e-10)
    b["year"]=b.rebuilt_mean
    b=join(b,pd.read_parquet(PHASE/"data/biotime2_10m_embeddings_features.parquet"))
    b=join(b,pd.read_parquet(PHASE/"data/biotime2_1km_earthenv_features.parquet",columns=["SSBS",HAB]))
    o=archived("BioTIME")
    check=b.set_index("SSBS").loc[o.SSBS]
    assert np.array_equal(check.SS,o.SS) and np.allclose(check[T],o[T],equal_nan=True)
    return join(b,o[["SSBS",*[c for c in o if c not in b]]]),annual

def dates(year):
    y=np.asarray(year,dtype=float);assert np.isfinite(y).all()
    gap=2020-y
    return dict(n=len(y),year_min=y.min(),year_max=y.max(),gap_min=gap.min(),gap_max=gap.max(),
        q25_median_q75=np.percentile(gap,[25,50,75]).tolist(),pre2017_pct=100*np.mean(y<2017),
        post2021_boundary_pct=100*np.mean(y>=2022),future_feature_pct=100*np.mean(y<2020),
        at_least_2017=int((y>=2017).sum()),within_two=int((abs(gap)<=2).sum()))

def masks(d):
    rules=dict(all=d.year.notna(),historical=d.year<2017,since2017=d.year>=2017,gap2=abs(d.year-2020)<=2)
    if "first_year" in d:
        rules.update(all_years_pre2017=d.last_year<2017,all_years_since2017=d.first_year>=2017,
                     all_years_gap2=(d.first_year>=2018)&(d.last_year<=2022))
    return rules

def biome(d):
    s=d["Biome" if "Biome" in d else "BIOME_MAP"].astype("string").str.lower()
    for a,b in [(" & "," and "),(" / ","/"),("temperate coniferous forest","temperate conifer forests"),("and scrubs","and scrub")]:
        s=s.str.replace(a,b,regex=False)
    return s

def probes(train,test):
    y=train[T]
    result=pd.DataFrame(index=test.index)
    for name,cols in zip(PROBES,[[CAN],ref.AEF_10M,ref.AEF_10M]):
        tr=train[cols]; va=test[cols]
        eligible=np.ones(len(va),dtype=bool)
        if name==PROBES[-1]:
            a,b=biome(train),biome(test)
            means=tr.groupby(a,observed=True).mean()
            eligible=b.isin(means.index).to_numpy(dtype=bool)
            tr=tr.to_numpy()-means.reindex(a).to_numpy()
            va=va.loc[eligible].to_numpy()-means.reindex(b[eligible]).to_numpy()
        pipe=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=1000))
        mat=np.full((len(test),3),np.nan)
        mat[eligible]=pipe.fit(tr,y).predict(va)
        result[[t+"__"+name for t in T]]=mat
        if name==PROBES[-1]:
            # Report both a literal biome-mean subtraction on supported test biomes
            # and a full-population sensitivity for unseen biome labels.
            complete=mat.copy()
            if (~eligible).any():
                unseen=test.loc[~eligible,cols].to_numpy()-train[cols].mean().to_numpy()
                complete[~eligible]=pipe.predict(unseen)
            result[[t+"__centered_global_fallback" for t in T]]=complete
    return result

def tables(d,panels,ck):
    b,annual=biotime()
    timing={k:dates(x) for k,x in [("PREDICTS",d.year),("BioTIME_mean",b.year),("BioTIME_first",b.first_year),
                  ("BioTIME_last",b.last_year),("BioTIME_site_year",annual.YEAR)]}
    for k,vals in timing.items():
        for stat,v in vals.items():ck.compare(["line10","timing",k,stat],v)
    spanning=int(((b.first_year<=2021)&(b.last_year>=2022)).sum())
    ck.compare(["line10","annual_input_verified_sites"],b.SSBS.nunique())
    ck.compare(["line10","post2021_spanning_sites"],spanning)
    assert spanning==168
    timing.update(post2021_spanning_sites=spanning,verified_sites=len(b),site_years=len(annual),
                  max_abs_rebuilt_mean_year_difference=float(abs(b.rebuilt_mean-b.mean_year).max()),
                  raw_visit_source=str(RAW_VISITS),raw_visit_sha256=digest(RAW_VISITS))
    s8=[];s9=[]
    for key,v in list(timing.items())[:5]:
        s8.append(dict(regime=key,cohort="all",record="timing",**{k:vv for k,vv in v.items() if k!="q25_median_q75"},
                       **dict(zip(["gap_q1","gap_median","gap_q3"],v["q25_median_q75"]))))
    for name,panel in {**panels,"BioTIME":b}.items():
        if name=="BioTIME": pr=probes(d,panel)
        else:
            pr=pd.concat([probes(panel[panel.fold!=f],panel[panel.fold==f]) for f in range(1,6)]).reindex(panel.index)
        augmented=pd.concat([panel,pr],axis=1)
        populations={name:augmented}
        if name=="BioTIME":populations["BioTIME_gt10km"]=augmented[augmented.dist_to_predicts_km>10]
        for pop,q in populations.items():
            external=name=="BioTIME"
            lookup=EXT if external else ARCH
            for t in T:
                for m in ["B5","M1","M2","M4","M5",*PROBES]:
                    c=t+"__"+lookup.get(m,m)
                    metrics=decomposition(q,t,c)
                    r,pn,pg=local_r(q.dropna(subset=[t]),CAN,c)
                    s9.append(dict(regime=pop,target=t,model=m,source_model=lookup.get(m,m),population_sites=len(q),
                               **metrics,pred_canopy_r_within=r,canopy_paired_sites=pn,canopy_paired_studies=pg,
                               biome_rule="training-supported biome required" if m==PROBES[-1] else "all",
                               fit_origin="PREDICTS external transfer" if external else "frozen outer folds"))
                    refkey={PROBES[0]:"canopy",PROBES[1]:"raw64"}.get(m,m)
                    group="strict10km" if pop=="BioTIME_gt10km" else "all"
                    path=["line10",name,group,"targets",t,"models",refkey]
                    if refkey in ["M2","M4","M5","B5","canopy","raw64"]:
                        for v,k in [("n_sites","n"),("n_studies","studies"),("pooled_R2","pooled_r2"),("within_study_r","within_r"),
                                    ("between_study_R2","between_r2"),("within_study_R2","within_r2")]:
                            ck.compare([*path,k],metrics[v])
                        if refkey in ["raw64","M2","M4","M5"]:ck.compare([*path,"r_prediction_canopy_within"],r)
                    if m==PROBES[-1] and t==T[-1] and pop==name:
                        for k,refk in [("n_sites","n"),("pooled_R2","pooled_r2"),("between_study_R2","between_r2"),
                                       ("within_study_R2","within_r2"),("within_study_r","within_r")]:
                            ck.compare(["macro","biome_ablation",name,"biome_centered",refk],metrics[k])
                    if m==PROBES[-1]:
                        # Matched raw-vs-centered ablation and explicitly named fallback
                        # keep the change in evaluation support visible in the same row.
                        raw_col=t+"__"+PROBES[1]
                        supported=q[q[c].notna()]
                        raw_scores=decomposition(supported,t,raw_col)
                        fallback_col=t+"__centered_global_fallback"
                        fallback_scores=decomposition(q,t,fallback_col)
                        for key,val in raw_scores.items():s9[-1]["matched_raw_"+key]=val
                        for key,val in fallback_scores.items():s9[-1]["global_fallback_"+key]=val
                        s9[-1]["matched_raw_pred_canopy_r_within"]=local_r(supported.dropna(subset=[t]),CAN,raw_col)[0]
                        s9[-1]["global_fallback_pred_canopy_r_within"]=local_r(q.dropna(subset=[t]),CAN,fallback_col)[0]
                        if t==T[-1] and pop==name:
                            for key,refk in [("n_sites","n"),("within_study_r","within_r"),("within_study_R2","within_r2")]:
                                ck.compare(["macro","biome_ablation",name,"raw",refk],raw_scores[key])
            for cohort,mask in masks(q).items():
                sub=q.loc[mask]
                ref_cohort=cohort if pop==name else {"all":"strict10km","all_years_gap2":"strict10km_all_years_gap2"}.get(cohort)
                for t in T:
                    if ref_cohort:
                        ck.compare(["line10",name,ref_cohort,"sites"],len(sub))
                    row=dict(regime=pop,record="heldout",cohort=cohort,target=t,cohort_sites=len(sub),cohort_studies=sub.SS.nunique())
                    models=["B5","M4","M5"]
                    cols=[t+"__"+lookup[m] for m in models]
                    ranked=sub.dropna(subset=[t,*cols])
                    row.update(rank_sites=len(ranked),rank_studies=ranked.SS.nunique(),study_bootstrap_draws=2000)
                    sums=rank_bootstrap(sub,t,cols)
                    for c,m,(rho,lo,hi,valid) in zip(cols,models,sums):
                        row.update({m+"_pooled_rho":rho,m+"_rho_ci_low":lo,m+"_rho_ci_high":hi,m+"_rho_valid_draws":valid})
                        if pop==name and cohort in ("all","historical","since2017","gap2"):
                            src=ck.reference["macro"]["pooled_spearman"][name][cohort][t]
                            if m in src:ck.compare(["macro","pooled_spearman",name,cohort,t,m],rho)
                        if m=="B5":continue
                        res=paired_delta(sub,t,c,cols[0])
                        row.update({m+"_"+k:v for k,v in res.items()})
                        if ref_cohort and res["delta"] is not None:
                            ck.compare(["line10",name,ref_cohort,"targets",t,"gains",m,"delta"],res["delta"])
                            # Replay the published 1,200-draw interval separately from Table S8.
                            aa=sub[["SS",t,c,cols[0]]].dropna()
                            # Preserve archive precision during this replay. Float32
                            # centering matters when a resampled study has almost no outcome variance.
                            cols_replay=[t,c,cols[0]]
                            centered=aa[cols_replay]-aa.groupby("SS")[cols_replay].transform("mean")
                            y,pm,pb=(centered[col] for col in cols_replay)
                            terms=pd.DataFrame(dict(SS=aa.SS,den=y*y,diff=(y-pb)**2-(y-pm)**2)).groupby("SS").sum()
                            den=terms.den.to_numpy();diff=terms["diff"].to_numpy()
                            w=weights(len(den),1200)
                            low,high,n_ok=interval_ratio(w@diff,w@den)
                            gain_path=["line10",name,ref_cohort,"targets",t,"gains",m]
                            ck.compare([*gain_path,"ci"],[low,high])
                            ck.compare([*gain_path,"valid_draws"],n_ok)
                    s8.append(row)
                    if ref_cohort:
                        # The audit uses joint support for 150 m canopy and 1 km habitat,
                        # then intersects that pair with focal-canopy support for the third coefficient.
                        pair=sub.dropna(subset=[t,CAN,HAB])
                        for c in (CAN,HAB,"canopy_10m"):
                            r,n,g=local_r(pair,t,c)
                            ck.compare(["line10",name,ref_cohort,"targets",t,"physical",c,"within_r"],r)
    for name,q in [("PREDICTS",d),("BioTIME",b)]:
        for cohort,mask in masks(q).items():
            sub=q.loc[mask]
            for t in T:
                pair=sub.dropna(subset=[t,CAN,HAB])
                row=dict(regime=name,cohort=cohort,target=t,record="physical",cohort_sites=len(sub),cohort_studies=sub.SS.nunique())
                for c in (CAN,HAB,"canopy_10m"):
                    r,n,g=local_r(pair,t,c)
                    row.update({c+"_within_r":r,c+"_sites":n,c+"_studies":g})
                row["canopy150_vs_Hnat_within_r"]=local_r(pair,CAN,HAB)[0]
                row["canopy10_vs_Hnat_within_r"]=local_r(pair,"canopy_10m",HAB)[0]
                all_three=pair.dropna(subset=["canopy_10m"])
                row["three_way_paired_sites"]=len(all_three)
                row["three_way_paired_studies"]=all_three.SS.nunique()
                for c in (CAN,HAB,"canopy_10m"):
                    row[c+"_three_way_paired_within_r"]=local_r(all_three,t,c)[0]
                s8.append(row)
    return save(s8,0),save(s9,1),timing

