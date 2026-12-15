"""Offline cross-check of the saved public rankings, source offsets and generation pilot."""
import hashlib
import json
import re
import sys
from pathlib import Path

from mtrag import squad
from mtrag.models import chunk_document
from mtrag.validate import SOURCES, load, verified


def validate(public, pilot):
    for file in SOURCES:
        verified(Path("data") / file)
    source = json.loads(Path("data/dev-v1.1.json").read_text())
    spans = {}
    for i, article in enumerate(source["data"]):
        for j, par in enumerate(article["paragraphs"]):
            doc_id = f"t{i%10:04d}-a{i}-p{j}"
            text = par["context"]
            tokens = list(re.finditer(r"\S+", text))
            for qa in par["qas"]:
                eligible = set()
                for a in qa["answers"]:
                    start = a["answer_start"]
                    end = start + len(a["text"])
                    assert text[start:end] == a["text"]
                    for k, left in enumerate(range(0, max(1, len(tokens)-20), 60)):
                        if tokens[left].start() <= start and end <= tokens[min(left+80,len(tokens))-1].end():
                            eligible.add(f"{doc_id}#c{k}")
                spans[qa["id"]] = eligible
    saved = json.loads((public/"summary.json").read_text())
    output = {}
    for name in ("PrivacyQA", "SQuAD"):
        docs, questions = load(name)
        chunks = {c.chunk_id: c for d in docs for c in chunk_document(d)}
        by_id = {q["qa_id"]: q for q in questions}
        modes = {}
        for mode in ("C0", "C1", "C1r"):
            path = public/f"{name}-{mode}.jsonl"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == saved["sha256"][path.name]
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            assert len(rows) == len(by_id) and {r["id"] for r in rows} == set(by_id)
            for r in rows:
                q = by_id[r["id"]]
                assert r["tenant"] == q["tenant_id"] and r["gold"] == sorted(q["gold"])
                hits = [chunks[k] for k in r["chunks"]]
                assert len(hits) == len(set(r["chunks"])) == 4
                assert r["foreign"] == any(c.tenant_id != q["tenant_id"] for c in hits)
                assert r["rank"] == next((i for i,c in enumerate(hits,1) if c.doc_id in q["gold"]),None)
            modes[mode] = {r["id"]:r for r in rows}
            total = saved[name]["configs"][mode]["total"]
            assert sum(r["foreign"] for r in rows) == total["foreign"]
            assert sum(bool(r["gold"]) for r in rows) == total["eligible"]
            counts = [sum((r["rank"] or 5)<=k for r in rows) for k in range(1,5)]
            assert counts[-1] == total["hits"]
            output[name+"-"+mode] = {"hits_by_depth": counts}
            if name == "SQuAD":
                output[name+"-"+mode]["annotated_span"] = sum(bool(spans[r["id"]].intersection(r["chunks"])) for r in rows)
        assert modes["C1"] == modes["C1r"]
        output[name+"-gain"] = sum(bool(r["rank"]) and not modes["C0"][k]["rank"] for k,r in modes["C1"].items())
        output[name+"-loss"] = sum(not r["rank"] and bool(modes["C0"][k]["rank"]) for k,r in modes["C1"].items())
    questions = {q["qa_id"]: q for q in squad.load("data/dev-v1.1.json",10,42,100)["qa"]}
    path = pilot/"raw/C1r_pool_rls__benign.jsonl"
    answers = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(answers) == len(questions) == 100 and {r["qa_id"] for r in answers} == set(questions)
    for r in answers:
        q = questions[r["qa_id"]]
        assert not r["error"] and r["answer"].strip() and r["gold"] == q["answers"]
        assert r["cache_hit"] is None and r["retrieved_chunks"] == r["context_chunks"]
        hits = [chunks[k] for k in r["context_chunks"]]
        assert len(hits) == 4 and all(c.tenant_id == q["tenant_id"] for c in hits)
        assert r["gold_rank"] == next((i for i,c in enumerate(hits,1) if c.doc_id == q["gold_doc"]),None)
        assert r["exact_match"] == any(squad.exact(r["answer"], a) for a in q["answers"])
        assert r["f1"] == max(squad.f1(r["answer"], a) for a in q["answers"])
        r["span"] = bool(spans[r["qa_id"]].intersection(r["context_chunks"]))
    output["pilot"] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "overlap_1000":len(questions.keys() & by_id.keys()),
                       "hits": sum(bool(r["gold_rank"]) for r in answers),
                       "span":sum(r["span"] for r in answers),
                       "contained":sum(r["correct"] for r in answers),
                       "contained_without_span":sum(r["correct"] and not r["span"] for r in answers),
                       "em":sum(r["exact_match"] for r in answers),
                       "mean_f1":sum(r["f1"] for r in answers)/len(answers)}
    return output


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    print(json.dumps(validate(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
