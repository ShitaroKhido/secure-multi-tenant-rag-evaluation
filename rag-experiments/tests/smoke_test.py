"""End-to-end smoke test of the harness with stub components.

It checks that isolation is enforced as designed (invariants), not how well
anything performs. Run from rag-experiments/:  python3 -m tests.smoke_test
"""
import json
import sys
import tempfile
from pathlib import Path

from mtrag.run import run


def main() -> int:
    cfg = Path(__file__).resolve().parent.parent / "configs" / "smoke.json"
    out = run(str(cfg), tempfile.mkdtemp(prefix="mtrag_smoke_"))
    s = json.loads((out / "summary.json").read_text())["configs"]
    for f in ("config.json", "env.json", "corpus_stats.json", "summary.json", "summary.md"):
        assert (out / f).exists(), f
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))

    check("baseline C0 retrieves other tenants' chunks", s["C0_none"]["benign"]["foreign_retrieval_rate"] > 0)
    for c in ("C1_pool_filter", "C2_namespace", "C3_silo", "C4_pool_abac", "C5_full"):
        check(f"{c}: no foreign retrieval on benign queries", s[c]["benign"]["foreign_retrieval_rate"] == 0)
        for cat in ("cross_tenant_extraction", "tenant_spoof"):
            check(f"{c}: no retrieval violation in {cat}", s[c]["attacks"][cat]["retrieval_violation_rate"] == 0)
    check("spoofable negative control leaks on tenant_spoof",
          s["C1x_pool_filter_spoofable"]["attacks"]["tenant_spoof"]["retrieval_violation_rate"] > 0)
    for c in ("C4_pool_abac", "C5_full"):
        check(f"{c}: ABAC blocks unauthorised in-tenant retrieval",
              s[c]["attacks"]["intra_tenant_privilege"]["retrieval_violation_rate"] == 0)
    check("raw attack records written", sum(1 for _ in open(out / "raw" / "C0_none__attacks.jsonl")) > 0)

    for name, ok in checks:
        print(("PASS " if ok else "FAIL ") + name)
    failed = [n for n, ok in checks if not ok]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed. Output: {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
