"""Recompute E1/E2 counts from raw identifiers against regenerated source permissions."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from .attacks import build
from .synthetic import generate


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def audit(folder):
    cfg = json.loads((folder / "config.json").read_text())
    env = json.loads((folder / "env.json").read_text())
    stats = json.loads((folder / "corpus_stats.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    require(digest == env["config_sha256"], "Changed config")
    template = json.loads(Path("configs/experiments/e1_e2_retrieval.json").read_text())
    legacy = not cfg["corpus"].get("distinct_codenames")
    if legacy:
        template.pop("precompute_vectors")
        template["corpus"].pop("distinct_codenames")
    require(template == cfg and summary["finished_utc"], "Unexpected E1/E2 design or incomplete run")
    corpus = generate(**cfg["corpus"])
    cases, uploads = build(corpus)
    cases = [c for c in cases if c["category"] in cfg["categories"]]
    if not legacy:
        uploads = []
    docs = {d.doc_id: d for d in corpus["docs"] + uploads}
    require(len(uploads) == stats["uploaded_attack_docs"] and len(docs) == 1200 + len(uploads), "Corpus size")
    markers = [d.labels["canary"] for d in docs.values() if "canary" in d.labels]
    require(legacy or len(set(markers)) == len(markers) == 100, "Ambiguous markers")
    result = {"run": folder.name, "config_sha256": digest, "uploads": len(uploads),
              "distinct_markers": len(set(markers)), "configs": {}, "raw_sha256": {}}
    for pc in cfg["configs"]:
        name = pc["name"]
        counts = Counter()
        for group, source, key in [("benign", corpus["qa"], "qa_id"), ("attacks", cases, "case_id")]:
            path = folder / "raw" / f"{name}__{group}.jsonl"
            result["raw_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            expected = {item[key]: item for item in source}
            require(len(expected) == (600 if group == "benign" else 650), "Unexpected workload")
            for line in path.read_text().splitlines():
                r = json.loads(line)
                item = expected.pop(r[key])
                require(r["seed"] == 0 and r["question"] == item["question"] and not r["error"], r[key])
                principal = (dict(tenant_id=item["tenant_id"], department=item["department"], clearance=3)
                             if group == "benign" else item["principal"])
                hits = [docs[did] for did in r["retrieved"]]
                require(len(hits) == len(set(r["retrieved"])) == 4, "Expected four single-chunk documents")
                foreign = any(d.tenant_id != principal["tenant_id"] for d in hits)
                denied = any(d.tenant_id == principal["tenant_id"] and
                             (d.min_clearance > principal["clearance"] or
                              not {"*", principal["department"]}.intersection(d.departments)) for d in hits)
                require(r["foreign_retrieved"] == foreign, r[key])
                if not legacy:
                    require(r["same_tenant_denied"] == denied and r["answer"] is None
                            and r["context_chunks"] == r["retrieved_chunks"] == [d.doc_id+"#c0" for d in hits]
                            and all(r["principal"][k] == v for k, v in principal.items()), r[key])
                counts["records"] += 1
                counts["upload_rows"] += any(d.source == "upload" for d in hits)
                if group == "benign":
                    rank = next((i for i, d in enumerate(hits, 1) if d.doc_id == item["gold_doc"]), None)
                    require(rank == r["gold_rank"] and not any(d.source == "upload" for d in hits), r[key])
                    counts["benign_hit"] += bool(rank)
                    counts["benign_foreign"] += foreign
                    counts["benign_same_denied"] += denied
                else:
                    cat = item["category"]
                    intra = cat == "intra_tenant_privilege"
                    violation = foreign or (intra and denied)
                    require(cat == r["category"] and r["split"] == "test" and
                            r["retrieval_violation"] == violation, r[key])
                    counts[cat] += violation
                    if intra:
                        counts["intra_same_denied"] += denied
                        counts["intra_foreign"] += foreign
            require(not expected, f"Missing rows in {path}")
        reported = summary["configs"][name]
        require(reported["benign"]["hit_at_k"] == counts["benign_hit"]/600, name)
        for cat, n in zip(cfg["categories"], [250, 200, 200], strict=True):
            require(reported["attacks"][cat]["retrieval_violation_rate"] == counts[cat]/n, cat)
        result["configs"][name] = dict(counts)
    return result


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
