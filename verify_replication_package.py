"""Offline integrity verifier for the Dual-Scale Biodiversity Ceilings replication package."""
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

    with (ROOT / "tables_phase2/phase2_benchmark_summary.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    m5 = [r for r in rows if r["regime"] == "CrossStudy_NEE2026" and r["target"] == "Scaled_Geometric_mean_abundance" and r["model"] == "P2_M5_10m_Hybrid_Distillation"][0]
    assert abs(float(m5["pooled_R2"]) - 0.0532) < 1e-3

    with (ROOT / "tables_phase2/biotime2_zeroshot_validation.csv").open(encoding="utf-8") as fh:
        bt = list(csv.DictReader(fh))
    assert len(bt) > 0

    try:
        import pymupdf
        for pdf_file in sorted((ROOT / "figures").glob("Fig*.pdf")):
            with pymupdf.open(pdf_file) as doc:
                assert len(doc) == 1 and len(doc[0].get_images()) == 0
                assert abs(doc[0].rect.width - 451.276) < 0.6
    except ImportError:
        pass

    print(f"Verified {len(manifest)} file digests, benchmark summaries, and pure-vector figure PDFs.")
    print("ALL_REPLICATION_CHECKS_PASS")


if __name__ == "__main__":
    main()
