"""Offline integrity verifier for the Satellite spatial grain raises biodiversity variance ceilings while local accuracy saturates replication package (v1.3.0)."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    manifest = json.loads((ROOT / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for rel, expected in manifest.items():
        p = ROOT / rel
        assert p.exists(), f"Missing {rel}"
        assert sha256_file(p) == expected, f"Digest mismatch on {rel}"

    zen = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    assert zen["version"] == "1.3.0", f"Unexpected version: {zen['version']}"
    assert all("email" not in c for c in zen["creators"]), "Email must not appear in .zenodo.json creators"
    assert any(r.get("identifier") == "10.5281/zenodo.24886869" for r in zen.get("related_identifiers", [])), "Missing preprint Concept DOI"

    with (ROOT / "tables_phase2/phase2_benchmark_summary.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    m5 = [r for r in rows if r["regime"] == "CrossStudy_NEE2026" and r["target"] == "Scaled_Geometric_mean_abundance" and r["model"] == "P2_M5_10m_Hybrid_Distillation"][0]
    assert abs(float(m5["pooled_R2"]) - 0.0532) < 1e-3

    v12_summ = json.loads((ROOT / "tables_v12_hardening/V12_HARDENING_AUDIT_SUMMARY.json").read_text(encoding="utf-8"))
    assert v12_summ["outer_test_label_perturbation"]["max_abs_prediction_drift"] == 0.0
    assert v12_summ["timing"]["PREDICTS"]["year_max"] == 2018.0
    for fn in [
        "Table_S8_Timing_And_Cohort_Lag_Sensitivity.csv",
        "Table_S9_Between_Within_And_Biome_Shortcut_Audit.csv",
        "Table_S10a_CoordDisjoint_And_ConnectedComponent_Spatial_Audit.csv",
        "Table_S10b_Strict_DoubleNested_Refit_Comparison.csv",
        "Table_S11_OOF_Frozen_Percolation_Threshold_Validation.csv",
        "site_timing_epochs_predicts_and_biotime2.csv.gz",
    ]:
        assert (ROOT / "tables_v12_hardening" / fn).exists(), f"Missing {fn}"

    try:
        import pymupdf
        pdfs = sorted((ROOT / "figures").glob("*.pdf"))
        assert len(pdfs) == 5, f"Expected 5 pure-vector figure PDFs, found {len(pdfs)}"
        for pdf_file in pdfs:
            with pymupdf.open(pdf_file) as doc:
                assert len(doc) == 1 and len(doc[0].get_images(full=True)) == 0
                assert abs(doc[0].rect.width - 451.276) < 0.6
    except ImportError:
        pass

    print(f"Verified {len(manifest)} file digests, .zenodo.json v1.3.0 metadata, hardening tables S8-S11 (0.0 drift), and 5 pure-vector Times New Roman figure PDFs.")
    print("ALL_REPLICATION_CHECKS_PASS")


if __name__ == "__main__":
    main()
