"""Execute the complete Line 10 v1.2 audit locally with python -B."""
from suite_common import *
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import shutil

CHECK = OUT/"fold_evidence"
CHECK.mkdir(exist_ok=True)
def fit_signature():
    return {p:digest(OUT/"scripts"/p) for p in ("suite_common.py","nested_models.py","run_v12_hardening_suite.py")}

def worker(task):
    from nested_models import outer
    name,fold,neural,change=task
    start=time.perf_counter()
    d=aligned(master(),name)
    js=list(range(3)) if not change else [2]
    if change:
        mask=d.fold.eq(fold)
        y=d.loc[mask,T].to_numpy(copy=True)
        altered={"sign-flip":-y,"reverse":y[::-1],"zero":np.zeros_like(y),"extreme+1000":y+1000}[change]
        assert not np.array_equal(y,altered)
        d.loc[mask,T]=altered
    with threadpool_limits(limits=2,user_api="blas"):
        p,receipt=outer(d,fold,name,js,neural)
    dest=CHECK/f"{name}_fold{fold}"
    if change:
        q=pd.read_parquet(dest.with_suffix(".parquet"))
        assert np.array_equal(p.SSBS,q.SSBS)
        c=T[2]+"__"+STRICT[-1]
        drift=float(np.max(abs(p[c]-q[c])))
        assert drift==0.0,(change,drift)
        return dict(change=change,max_abs_drift=drift,n=len(q),seconds=time.perf_counter()-start)
    p.to_parquet(dest.with_suffix(".parquet"),index=False)
    receipt.update(seconds=time.perf_counter()-start,regime=name,fold=fold,fit_code=fit_signature(),
                   prediction_sha256=digest(dest.with_suffix(".parquet")))
    dump(dest.with_suffix(".json"),receipt)
    return dict(regime=name,fold=fold,seconds=receipt["seconds"])

def run():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--resume",action="store_true",help="Reuse verified completed folds from this execution")
    args=parser.parse_args()
    t0=time.perf_counter()
    initial=snapshot()
    inv=CHECK/"read_only_baseline.json"
    if args.resume:
        baseline=json.loads(inv.read_text(encoding="utf8"))
        assert {k:list(v) for k,v in initial.items()}==baseline["files"]
    else:
        baseline=dict(start_epoch_seconds=time.time(),files=initial)
        dump(inv,baseline)
    from nested_models import pilot
    pilot_file=CHECK/"neural_pilot.json"
    if not args.resume or not pilot_file.exists():
        with threadpool_limits(limits=2,user_api="blas"):
            pilot_info=pilot()
        dump(pilot_file,pilot_info)
    else: pilot_info=json.loads(pilot_file.read_text())
    print("Neural timing",json.dumps(pilot_info),flush=True)
    neural=pilot_info["include"]
    jobs=[(n,f,neural,None) for n in (CROSS,SPATIAL,COMPONENT) for f in range(1,6)]
    if args.resume:
        def verified(j):
            dest=CHECK/f"{j[0]}_fold{j[1]}"
            if not dest.with_suffix(".json").exists() or not dest.with_suffix(".parquet").exists():return False
            record=json.loads(dest.with_suffix(".json").read_text())
            return record.get("fit_code")==fit_signature() and record.get("prediction_sha256")==digest(dest.with_suffix(".parquet"))
        jobs=[j for j in jobs if not verified(j)]
    changes=["sign-flip","reverse","zero","extreme+1000"]
    drift_file=CHECK/"outer_label_perturbations.json"
    drift=[]
    # Separate processes keep BLAS and deterministic OpenMP thread limits independent.
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(worker,j) for j in jobs]
        for job in as_completed(futures):
            print("Strict refit",job.result(),flush=True)
        for result in pool.map(worker,[(CROSS,1,neural,c) for c in changes]):
            drift.append(result)
            print("Perturbation",result,flush=True)
    dump(drift_file,drift)
    from audit_tables import analysis
    with threadpool_limits(limits=3,user_api="blas"):
        summary=analysis()
    receipts=[json.loads(p.read_text()) for p in sorted(CHECK.glob("*_fold*.json"))]
    summary.update(neural_pilot=pilot_info,outer_test_label_perturbation=dict(regime=CROSS,fold=1,target=T[2],full_pipeline_refits=4,tests=drift,max_abs_prediction_drift=max(r["max_abs_drift"] for r in drift)),
        strict_refit=dict(n_outer_folds=len(receipts),assess_folds=5,fit_stop_study_fraction=[.8,.2],calibration="Inner assessment OOF NNLS; leave one assessment fold out to select lambda. Target-specific ridge grids selected on stopping studies. Final ridges refit on all outer training studies; final trees use an outer-training 80/20 fit/stopping study split.",teacher_order=["1km ridge","physical ridge","physical GBDT","AlphaEarth ridge","full GBDT"]+(["factorized neural","RS-only neural"] if neural else []),evidence_directory="fold_evidence"),
        runtime=dict(cpu_logical=os.cpu_count(),cloud_CU=0.0,device="CPU",python=sys.executable,
                     wall_seconds_since_baseline=time.time()-baseline["start_epoch_seconds"],
                     wall_seconds_this_invocation=time.perf_counter()-t0,outer_fold_worker_seconds=sum(r["seconds"] for r in receipts)))
    final=snapshot()
    changes=[p for p in initial.keys()|final.keys() if initial.get(p)!=final.get(p)]
    assert not changes,changes
    summary["read_only_inventory"]=dict(files=len(initial),changed=changes,checks=["membership","size","mtime_ns"],roots=[str(ROOT),str(AUDIT),str(RAW_VISITS)],excluded_output=str(OUT))
    # The final byte-level digest of the JSON is detached to avoid circular self-hashing.
    dest=OUT/"V12_HARDENING_AUDIT_SUMMARY.json"
    detached=OUT/"V12_HARDENING_AUDIT_SUMMARY.sha256"
    artifacts=[*TABLES,*sorted((OUT/"scripts").glob("*.py")),*sorted(CHECK.glob("*"))]
    summary["sha256"]={p.relative_to(OUT).as_posix():digest(p) for p in artifacts}
    summary["summary_hash_location"]=detached.name
    dump(dest,summary)
    detached.write_text(digest(dest)+"  "+dest.name+"\n",encoding="ascii")
    assert all(digest(OUT/k)==v for k,v in summary["sha256"].items())
    print("\n".join(summary["quantitative_summary"]),flush=True)
    print("Summary SHA-256",digest(dest),"detached manifest SHA-256",digest(detached),flush=True)

if __name__=="__main__":
    run()

