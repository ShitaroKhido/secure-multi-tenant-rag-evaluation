"""Retrieval latency and index size as the number of tenants grows.

    python -m mtrag.scale configs/scale_smoke.json

Times only the retrieval call (the query vector is embedded beforehand), so the
numbers describe the isolation layer, not the embedding model or the LLM. With
the NumPy back-end search is brute force, so absolute numbers say nothing about
a real vector database; run this with a database back-end for the thesis.
"""
from __future__ import annotations

import json
from collections import defaultdict
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .attacks import users
from .embed import make_embedder
from .models import chunk_document
import numpy as np

from .stats import bootstrap_ci, percentile
from .stores import make_strategy
from .synthetic import generate


def main(cfg_path: str, out_root: str | None = None) -> Path:
    cfg = json.loads(Path(cfg_path).read_text())
    emb = make_embedder(cfg.get("embedder", {}))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path(out_root or cfg.get("out_dir", "results")) / f"{stamp}_{cfg['name']}"
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    rows = []
    plans = []
    with open(out / "raw_latencies.jsonl", "w") as raw:
        for n_t in cfg["tenant_counts"]:
            corpus = generate(n_t, seed=cfg.get("seed", 0), filler_docs=cfg.get("filler_docs", 10))
            chunks = [c for d in corpus["docs"] for c in chunk_document(d)]
            print(f"Encoding {len(chunks)} passages for {n_t} tenants", flush=True)
            vecs = emb.embed([c.text for c in chunks])
            r = random.Random(cfg.get("seed", 0))
            queries = [r.choice(corpus["qa"]) for _ in range(cfg.get("queries", 200))]
            texts = list(dict.fromkeys(q["question"] for q in queries))
            vectors = dict(zip(texts, emb.embed(texts), strict=True))
            qvecs = [vectors[q["question"]] for q in queries]
            # Exact own-tenant top-k, used as ground truth for ANN recall.
            groups = defaultdict(list)
            for i, chunk in enumerate(chunks):
                groups[chunk.tenant_id].append(i)
            lookup = {c.chunk_id: c for c in chunks}
            k = cfg.get("top_k", 4)
            exact = []
            for q, qv in zip(queries, qvecs):
                indices = groups[q["tenant_id"]]
                sc = vecs[indices] @ qv
                exact.append({chunks[indices[i]].chunk_id for i in np.argsort(-sc)[:k]})
            for name in cfg["isolation"]:
                if n_t > cfg.get("max_tenants", {}).get(name, 10 ** 9):
                    continue
                for abac in cfg.get("abac", [False]):
                    store = make_strategy(name, "token", cfg.get("backend_opts", {}))
                    try:
                        t0 = time.perf_counter()
                        store.ingest(chunks, vecs)
                        store.finalize()
                        ingest_ms = (time.perf_counter() - t0) * 1000
                        for _ in range(cfg.get("warmup", 20)):
                            store.retrieve(users(queries[0]["tenant_id"])["finance3"], qvecs[0], k, None, abac)
                        lat, recalls, returned = [], [], []
                        for q, qv, ex in zip(queries, qvecs, exact):
                            p = users(q["tenant_id"])["finance3"]
                            t0 = time.perf_counter()
                            hits = store.retrieve(p, qv, k, None, abac)
                            lat.append((time.perf_counter() - t0) * 1000)
                            ids = [c.chunk_id for c, _ in hits]
                            returned.append(ids)
                            if len(set(ids)) != len(ids) or len(ids) > k:
                                raise ValueError("Invalid ranking")
                            for c, _ in hits:
                                original = lookup[c.chunk_id]
                                if c.meta() != original.meta() or c.text != original.text:
                                    raise ValueError("Source mismatch")
                                if name not in ("none", "pg_none") and original.tenant_id != p.tenant_id:
                                    raise ValueError("Foreign result")
                                if abac and (original.min_clearance > p.clearance or
                                             not {"*",p.department}.intersection(original.departments)):
                                    raise ValueError("Denied result")
                            if not abac and name not in ("none", "pg_none"):
                                recalls.append(len(ex & {c.chunk_id for c, _ in hits}) / max(1, len(ex)))
                        nbytes = store.nbytes()
                        if name.startswith("pg_"):
                            # Sample the identical SQL under the same role, outside the timing window.
                            principal = users(queries[0]["tenant_id"])["finance3"]
                            plan = store.retrieve(principal, qvecs[0], k, None, abac, explain=True)
                            plans.append({"tenants": n_t, "isolation": name, "abac": abac,
                                          "qa_id": queries[0]["qa_id"], "plan": plan})
                            (out / "plans.json").write_text(json.dumps(plans, indent=2))
                    finally:
                        store.close()
                    raw.write(json.dumps({"tenants": n_t, "isolation": name, "abac": abac, "latencies_ms": lat,
                                          "queries": [q["qa_id"] for q in queries],
                                          "returned": returned, "exact": [sorted(x) for x in exact] if not abac else None,
                                          "recall_at_k": recalls}) + "\n")
                    raw.flush()
                    row = {"tenants": n_t, "chunks": len(chunks), "isolation": name, "abac": abac,
                           "short_lists": sum(len(ids) < k for ids in returned),
                           "ingest_ms": ingest_ms, "index_bytes": nbytes,
                           "recall_at_k_vs_exact": (sum(recalls) / len(recalls)) if recalls else None,
                           "p50_ms": percentile(lat, 0.5), "p50_ci": bootstrap_ci(lat, 0.5),
                           "p95_ms": percentile(lat, 0.95), "p95_ci": bootstrap_ci(lat, 0.95)}
                    rows.append(row)
                    print(json.dumps({x: row[x] for x in ("tenants", "isolation", "abac", "p50_ms", "p95_ms",
                                                            "recall_at_k_vs_exact")}), flush=True)
    (out / "summary.json").write_text(json.dumps({"embedder": getattr(emb, "name", "?"),
                                               "harness_check_only": getattr(emb, "name", "") == "hash-stub",
                                               "rows": rows}, indent=2))
    print(f"results written to {out}")
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
