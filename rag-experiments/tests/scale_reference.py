"""Offline E6 sensitivity analysis. Re-encode the collection, exhaustively rank eligible
records with cosine similarity at database precision and compare the saved ordered IDs.
This never connects to the DB or modifies a run.
"""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
from mtrag.embed import make_embedder
from mtrag.evaluate import check, config, lines, read
from mtrag.models import chunk_document
from mtrag.synthetic import generate


def unit(vectors):
    # pgvector input was rendered to six decimal places and stored as float32.
    x = np.round(vectors.astype(np.float64), 6).astype(np.float32).astype(np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def evaluate(folder):
    cfg = config("e6_scale")
    check(read(folder/"config.json")==cfg,"Mismatched scale design")
    engine = make_embedder(cfg["embedder"])
    check(engine.name==read(folder/"summary.json")["embedder"] and "@5c38ec7c" in engine.name, "Embedding revision")
    data = list(lines(folder/"raw_latencies.jsonl"))
    result = []
    for n in cfg["tenant_counts"]:
        rows = [x for x in data if x["tenants"]==n]
        corpus = generate(n, cfg["seed"], cfg["filler_docs"])
        chunks = [c for d in corpus["docs"] for c in chunk_document(d)]
        print("Reconstructing",n,"tenants",flush=True,file=sys.stderr)
        vecs = unit(engine.embed([c.text for c in chunks]))
        by_tenant = defaultdict(list)
        for i,c in enumerate(chunks):
            by_tenant[c.tenant_id].append(i)
        questions = {q["qa_id"]:q for q in corpus["qa"]}
        texts = list(dict.fromkeys(questions[i]["question"] for i in rows[0]["queries"]))
        qvecs = dict(zip(texts, unit(engine.embed(texts)), strict=True))

        @lru_cache(None)
        def reference(qid, abac):
            q = questions[qid]
            eligible = [i for i in by_tenant[q["tenant_id"]] if not abac or
                        (chunks[i].min_clearance<=3 and {"finance","*"}.intersection(chunks[i].departments))]
            scores = vecs[eligible] @ qvecs[q["question"]]
            order = sorted(range(len(eligible)), key=lambda i: -scores[i])
            return [chunks[eligible[i]].chunk_id for i in order[:4]], float(scores[order[3]]-scores[order[4]])

        for r in rows:
            total = exact = ordered = close = 0
            for qid,hits in zip(r["queries"],r["returned"], strict=True):
                target, gap = reference(qid, r["abac"])
                total += len(set(target).intersection(hits))
                exact += int(set(target)==set(hits))
                ordered += int(target==hits)
                close += int(gap<1e-6)
            m = len(r["queries"])
            check(m==1000,"Incomplete condition")
            result.append(dict(tenants=n,layout=r["isolation"],abac=r["abac"],queries=m,top_four_total=total,
                               recall=total/(4*m),same_set=exact,same_order=ordered,margin_below_1e_6=close))
    check(len(result)==len(data)==30,"Expected 30 conditions")
    return dict(embedder=engine.name,conditions=result)

if __name__=="__main__":
    print(json.dumps(evaluate(Path(sys.argv[1])),indent=2))
