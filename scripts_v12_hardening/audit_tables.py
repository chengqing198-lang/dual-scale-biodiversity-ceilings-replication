"""Assemble paired comparisons, freeze spatial subsets and verify archived evidence."""
from timing_probes import *
from thresholds import thresholds
from functools import partial
import re

def coordinates(q):
    counts={}
    for label,cols in [("study",["SS"]),("centroid_block",["spatial_block"]),("exact_coords",["Longitude","Latitude"])]:
        shared=q.groupby(cols,observed=True).fold.transform("nunique")>1
        counts[label]=[len(q.loc[shared,cols].drop_duplicates()),int(shared.sum())]
    coords=shared
    cells=np.floor(q[["Longitude","Latitude"]]/5).astype(int).assign(fold=q.fold)
    counts["site_5deg_blocks_split"]=int((cells.groupby(["Longitude","Latitude"]).fold.nunique()>1).sum())
    pairs=pd.MultiIndex.from_frame(q[["Longitude","Latitude"]])
    for f in range(1,6):
        test=q.fold==f
        assert np.array_equal(pairs[test].isin(pairs[~test]),coords[test])
    return counts,coords

def strict_predictions(q,name):
    base=OUT/"fold_evidence"
    p=pd.concat([pd.read_parquet(base/f"{name}_fold{i}.parquet") for i in range(1,6)],ignore_index=True)
    p=p.set_index("SSBS",verify_integrity=True).loc[q.SSBS]
    assert np.array_equal(p.fold,q.fold) and np.isfinite(p.to_numpy(float)).all()
    return pd.concat([q.reset_index(drop=True),p.drop(columns="fold").reset_index(drop=True)],axis=1)

def model_diff(q,t,strict,archive,comparator):
    keys=["SS","fold",t]
    s=ref.study_scores(q[keys+[strict]],t,strict)
    b=ref.study_scores(q[keys+[archive]],t,archive)
    return [dict(metric=m,comparator=comparator,n_sites=s.n.sum(),n_studies=len(s),**stats)
            for m,stats in comparison(s,b).items()]

def spatial_tables(d,panels,ck):
    s10a=[];s10b=[];coord={}
    for name,q in panels.items():
        counts,shared=coordinates(q)
        coord[name]=counts
        for k,val in counts.items():ck.compare(["line10","folds",name,k],val)
        s10a.append(dict(regime=name,record="spatial_overlap",n_sites=len(q),n_studies=q.SS.nunique(),shared_exact_pairs=counts["exact_coords"][0],
                         shared_exact_site_rows=counts["exact_coords"][1],split_site_5deg_cells=counts["site_5deg_blocks_split"],
                         split_studies=counts["study"][0],split_centroid_blocks=counts["centroid_block"][0]))
        if name==CROSS:
            sub=q.loc[~shared]
            assert coordinates(sub)[0]["exact_coords"]==[0,0]
            s10a+=score_panel(sub,"CrossStudy_ZeroSharedCoord","v1.1.0",ARCH,"B5",["Nystrom_SBM"])
            coord["CrossStudy_ZeroSharedCoord"]=dict(n_sites=len(sub),studies=sub.SS.nunique(),shared_exact_pairs=0,
                                    kept_sites_by_fold=sub.groupby("fold").size().to_dict())
        s10b+=score_panel(q,name,"v1.1.0",{k:v for k,v in ARCH.items() if k!="Nystrom_SBM"},"B5")
        st=strict_predictions(q,name)
        labels=dict(zip(["1km_CHANS_Ridge","M1","M2","M3","M5"],STRICT))
        for neural in ("FactorizedNeuralCHANS","RSOnly"):
            if T[0]+"__"+neural in st:labels[neural]=neural
        s10b+=score_panel(st,name,"StrictDoubleNested_v12",labels,"1km_CHANS_Ridge")
        for t in T:
            for comp,c in [("archived_B5",ARCH["B5"]),("archived_M5",ARCH["M5"])]:
                for result in model_diff(st,t,t+"__"+STRICT[-1],t+"__"+c,comp):
                    s10b.append(dict(regime=name,target=t,version="StrictDoubleNested_v12_vs_v1.1.0",model="M5",record="paired_difference",status="estimated",**result))
    fold,component=components(d)
    cc=strict_predictions(d.assign(fold=fold),COMPONENT)
    for f,item in component["folds"].items():
        s10a.append(dict(regime=COMPONENT,record="component_fold",fold=f,n_sites=item["sites"],n_studies=item["studies"],
                         fold_cells=item["cells"],fold_components=item["components"],component_count=component["count"],
                         max_component_sites=component["max_component_sites"],max_component_studies=component["max_component_studies"],
                         split_studies=0,split_site_5deg_cells=0))
    s10a+=score_panel(cc,COMPONENT,"StrictDoubleNested_v12",dict(zip(["1km_CHANS_Ridge","M1","M2","M3","M5"],STRICT)),"1km_CHANS_Ridge")
    return save(s10a,2),save(s10b,3),coord,component

def analysis():
    start=time.perf_counter()
    ck=Crosscheck();d=master()
    panels={k:aligned(d,k,True) for k in (CROSS,SPATIAL)}
    fold_checks={}
    for name,q,fold,block in common.regimes(d):
        a=panels[name].set_index("SSBS").loc[q.SSBS]
        phase1=pd.read_parquet(ROOT/"results/predictions"/f"oof_predictions_{name}.parquet",
                               columns=["SSBS","SS","fold","spatial_block"]).set_index("SSBS",verify_integrity=True).loc[q.SSBS]
        assert np.array_equal(a[["SS","fold","spatial_block"]],phase1[["SS","fold","spatial_block"]])
        assert np.array_equal(a.spatial_block,block)
        count=int(np.sum(a.fold.to_numpy()!=fold))
        if name==CROSS:assert count==0
        fold_checks[name]=dict(phase1_vs_phase2_fold_disagreements=0,regenerated_fold_disagreements=count,
                               regenerated_centroid_cell_disagreements=0,source_used="archived Phase 2, verified against frozen Phase 1")
    print("Reconstructing visits, temporal contrasts and isolated shortcut probes",flush=True)
    s8,s9,timing=tables(d,panels,ck)
    print("Timing verified:",timing["site_years"],"site-years;",timing["post2021_spanning_sites"],"spanning sites",flush=True)
    s10a,s10b,coord,cc=spatial_tables(d,panels,ck)
    print("Scored spatial and double-nested comparisons",flush=True)
    s11=thresholds(d,panels)
    hashes={}
    for k,v in ck.reference["line10"]["input_hashes"].items():
        p=next(ROOT.rglob(k));hashes[k]=digest(p)
        assert hashes[k]==v,k
    tf=s11[s11.record=="OOF"]
    assert len(tf)==18 and len(s11[s11.record=="frozen_fold"])==90
    assert len(s9)==4*3*8
    finite_checks={}
    def require_finite(tag,frame,cols):
        assert np.isfinite(frame[cols].to_numpy(dtype=float)).all(),tag
        finite_checks[tag]=dict(rows=len(frame),columns=cols)
    require_finite("between_within",s9,["pooled_R2","between_study_R2","within_study_R2","within_study_r","pred_canopy_r_within"])
    for tag,frame in [("spatial",s10a),("double_nested",s10b)]:
        mask=(frame.record=="model")&(frame.status=="estimated")
        require_finite(tag,frame[mask],["pooled_R2","within_study_R2","within_study_rho_mean","pair_concordance_halfcredit"])
        pair=frame[(frame.record=="paired_difference")&(frame.status=="estimated")]
        require_finite(tag+"_inference",pair,["delta","ci_low","ci_high","wilcoxon_p"])
        assert pair.bootstrap_valid.eq(2000).all()
    require_finite("OOF_thresholds",tf,["within_MSE_hinge","within_MSE_linear","Delta_within_R2_OOF","delta_ci_low","delta_ci_high",
                                         "wilcoxon_p_one_sided","wilcoxon_p_two_sided"])
    assert tf.bootstrap_valid.eq(2000).all()
    subset=s9[(s9.regime==CROSS)&(s9.target==T[-1])].set_index("model")
    compare=s10b[(s10b.regime==CROSS)&(s10b.target==T[-1])&(s10b.model=="M5")]
    v=compare[compare.record=="model"].set_index("version").within_study_R2
    delta=compare[(compare.comparator=="archived_B5")&(compare.metric=="within_study_R2")].iloc[0]
    sig=int((tf.delta_ci_low>0).sum())
    cc_gain=s10a[(s10a.regime==COMPONENT)&(s10a.target==T[-1])&(s10a.metric=="within_study_R2")].iloc[0]
    def records(frame):
        return json.loads(frame.to_json(orient="records",double_precision=15))
    lines=[
        f"1. PREDICTS 1984-2018, median lag {timing['PREDICTS']['q25_median_q75'][1]:g} years; {timing['PREDICTS']['within_two']} sites within two years. BioTIME: {timing['site_years']} site-years; {timing['post2021_spanning_sites']} sites span 2021-22.",
        f"2. Cross-study log richness, focal ridge within r {subset.loc[PROBES[1],'within_study_r']:.4f}, biome-centered within r {subset.loc[PROBES[2],'within_study_r']:.4f}.",
        f"3. Cross-study {coord[CROSS]['exact_coords'][0]} shared coordinates / {coord[CROSS]['exact_coords'][1]} rows. Spatial blocks split {coord[SPATIAL]['site_5deg_blocks_split']} actual cells. {cc['count']} study-cell components with zero overlap; log-richness M5 minus 1km ridge {cc_gain.delta:+.4f} [{cc_gain.ci_low:+.4f}, {cc_gain.ci_high:+.4f}].",
        f"4. Cross-study log-richness M5 within R2: archived {v['v1.1.0']:.4f}, strict CPU {v['StrictDoubleNested_v12']:.4f}; strict minus archived B5 {delta.delta:+.4f} [{delta.ci_low:+.4f}, {delta.ci_high:+.4f}].",
        f"5. Frozen hinges improved within R2 in {int((tf.Delta_within_R2_OOF>0).sum())}/18 contrasts; {sig}/18 paired 95% intervals wholly above zero."
    ]
    from importlib.metadata import version
    old_runtime=json.loads((PHASE/"results/tables/phase2_run_audit.json").read_text())
    return dict(timing=timing,spatial_overlap=coord,connected_components=cc,valid_metric_checks=finite_checks,
        software=dict(python=sys.version,local_versions={k:version(k) for k in ("numpy","pandas","scipy","scikit-learn","lightgbm","torch")},
                      archived_device=old_runtime["device"],archived_lightgbm=old_runtime["lightgbm_version"],
                      archived_torch=old_runtime["torch_version"]),
        verification=dict(reference=str(AUDIT/"line9_10_diagnostics_summary.json"),reference_sha256=digest(AUDIT/"line9_10_diagnostics_summary.json"),
            n_scalar_or_vector_checks=len(ck.diffs),max_abs_diff=max(ck.diffs.values()),absolute_differences=ck.diffs,
            original_input_sha256=hashes,frozen_fold_checks=fold_checks,bootstrap_note="Timing point estimates and a separate 1200-draw replay compared to audit. New CIs use 2000 draws."),
        estimands=dict(bootstrap="Paired sampling of whole studies with replacement, 2000 draws, percentile CI, seed 20261207. For Spearman ties and ranks are recomputed in each replicate. Undefined draws excluded with counts reported.",
             sparse_fields="NA in tables denotes inapplicable row type, unavailable archive target, non-estimable contrast or zero variance; counts accompany estimates.",
             temporal="Study means recomputed within each retained cohort. 150m canopy and 1km habitat share complete-case support; focal canopy additionally requires focal measurement.",
             biome="Primary centered estimates use training-supported canonical biomes. Matched_raw columns use identical evaluation sites. Global_fallback columns retain every site by subtracting the training-wide feature mean for unseen biome labels. BioTIME probes fit on full PREDICTS.",
             ranking="Study rho averages nonconstant studies with at least 10 sites. Pair concordance pools outcome-unequal pairs with half-credit for tied predictions.",
             spatial="Cells are floor(longitude/5), floor(latitude/5). All archived test rows sharing an exact pair across folds are removed for zero-coordinate scoring.",
             thresholds="Two-slope continuous hinge, study-demeaned, 15-point grid. Linear and hinge MSE use within-study deviations. Full-data H* bootstrap resamples whole studies 500 times with reselection and inverted-CDF quantiles. Reversal estimates are held-out tropical FE contrasts conditional on each training-selected cut; unidentifiable contrasts are NA.",
             inference="Wilcoxon on paired per-study MSE for R2, rank metric differences for rank tests. Threshold one-sided alternative favors hinge. No multiplicity correction."),
        quantitative_summary=lines,
        physical_correlations=records(s8[s8.record=="physical"].dropna(axis=1,how="all")),
        temporal_heldout=records(s8[s8.record=="heldout"].dropna(axis=1,how="all")),
        between_within_audit=records(s9),
        strict_and_spatial_comparisons=records(pd.concat([s10a[s10a.record=="paired_difference"],
                                                          s10b[s10b.record=="paired_difference"]]).dropna(axis=1,how="all")),
        threshold_results=records(tf.dropna(axis=1,how="all")),
        tropical_reversals=dict(fold_predictor_target_tests=int((s11.record=="frozen_fold").sum()),
            estimable=int(s11.sign_reversal.notna().sum()),direction_counts=s11.dominance_below_to_above.dropna().value_counts().to_dict()),
        table_rows={p.name:len(q) for p,q in zip(TABLES,[s8,s9,s10a,s10b,s11])},analysis_seconds=time.perf_counter()-start)

