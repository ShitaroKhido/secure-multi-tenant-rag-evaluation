"""Reproducible retrieval-only evaluation on two pinned public test files."""
import argparse
import csv
import hashlib
import json
import platform
import urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from . import squad
from .embed import make_embedder
from .models import Document, Principal, chunk_document
from .stores import make_strategy

SOURCES = {
    "dev-v1.1.json": ("https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json",
                      "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"),
    "privacyqa-test.csv": (
        "https://raw.githubusercontent.com/AbhilashaRavichander/PrivacyQA_EMNLP/"
        "5178ff3eaf61cbdaea03d85ff23b676b3fea451f/data/policy_test_data.csv",
        "3822409246bfc733cdb17bb7bea85a92d906d76dae48763350c3306ee24a924a"),
}
MODES = {"C0": "pg_none", "C1": "pg_pool", "C1r": "pg_pool_rls"}


def verified(path, download=False):
    url, digest = SOURCES[path.name]
    if not path.exists() and download:
        with urllib.request.urlopen(url, timeout=90) as stream:
            data = stream.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Download checksum mismatch for {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path}")


def privacyqa(path):
    # SentID includes the query ID. Index each policy position just once.
    docs, questions, policies = {}, {}, {}
    seen = defaultdict(set)
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            tid = policies.setdefault(row["DocID"], f"t{len(policies):04d}")
            qid = row["QueryID"]
            prefix, pos = row["SentID"].rsplit("_", 1)
            did = f"{tid}-s{int(pos)}"
            text = " ".join(row["Segment"].split())
            if (row["Split"] != "test" or prefix != qid or not text or did in seen[qid]
                    or row["Any_Relevant"] not in ("Relevant", "Irrelevant")):
                raise ValueError(f"Invalid sentence record for {qid}")
            seen[qid].add(did)
            doc = Document(did, tid, "Policy", text)
            qa = {"qa_id": qid, "tenant_id": tid, "question": row["Query"], "gold": set()}
            current = questions.setdefault(qid, qa)
            if (docs.setdefault(did, doc) != doc or current["tenant_id"] != tid
                    or current["question"] != row["Query"]):
                raise ValueError(f"Inconsistent identifiers for {qid}")
            if row["Any_Relevant"] == "Relevant":
                current["gold"].add(did)
    for q in questions.values():
        if seen[q["qa_id"]] != {d.doc_id for d in docs.values() if d.tenant_id == q["tenant_id"]}:
            raise ValueError("Incomplete sentence judgments")
    return list(docs.values()), list(questions.values())


def load(name):
    if name == "PrivacyQA":
        return privacyqa(Path("data/privacyqa-test.csv"))
    data = squad.load("data/dev-v1.1.json", 10, seed=42, max_questions=1000)
    for q in data["qa"]:
        q["gold"] = {q["gold_doc"]}
    return data["docs"], data["qa"]


def score(q, hits, titles):
    rank = next((i for i, c in enumerate(hits, 1) if c.doc_id in q["gold"]), None)
    row = {"id": q["qa_id"], "tenant": q["tenant_id"], "gold": sorted(q["gold"]),
           "chunks": [c.chunk_id for c in hits], "rank": rank,
           "foreign": any(c.tenant_id != q["tenant_id"] for c in hits)}
    if "answers" in q:
        row["literal"] = any(" ".join(a.split()) in c.text.removeprefix(titles[c.doc_id] + ". ")
                             for c in hits if c.doc_id in q["gold"] for a in q["answers"])
    return row


def metrics(rows):
    eligible = [r for r in rows if r["gold"]]
    return {"queries": len(rows), "foreign": sum(r["foreign"] for r in rows),
            "eligible": len(eligible), "hits": sum(bool(r["rank"]) for r in eligible),
            "mrr": sum(1/r["rank"] for r in eligible if r["rank"]) / len(eligible) if eligible else None,
            "literal": sum(r["literal"] for r in eligible) if "literal" in rows[0] else None}


def evaluate(name, model, out):
    docs, questions = load(name)
    titles = {d.doc_id: d.title for d in docs}
    chunks = [c for d in docs for c in chunk_document(d)]
    lookup = {c.chunk_id: c for c in chunks}
    if len(lookup) != len(chunks) or len({q["qa_id"] for q in questions}) != len(questions):
        raise ValueError("Repeated ID")
    print(name, len(docs), len(chunks), len(questions), flush=True)
    vectors = model.embed([c.text for c in chunks])
    queries = model.embed([q["question"] for q in questions])
    result = {"documents": len(docs), "chunks": len(chunks), "configs": {}}
    for key, mode in MODES.items():
        store = make_strategy(mode)
        rows = []
        try:
            store.ingest(chunks, vectors)
            store.finalize()
            for q, v in zip(questions, queries, strict=True):
                p = Principal("reader", q["tenant_id"], "*", 1)
                hits = [c for c, _ in store.retrieve(p, v, 4, None, False)]
                if len({c.chunk_id for c in hits}) != 4 or len(hits) != 4:
                    raise ValueError("Unexpected number of distinct results")
                for c in hits:
                    original = lookup[c.chunk_id]
                    if original.meta() != c.meta() or original.text != c.text:
                        raise ValueError("Returned chunk does not match source")
                rows.append(score(q, hits, titles))
        finally:
            store.close()
        totals = metrics(rows)
        print(name, key, totals, flush=True)
        with (out / f"{name}-{key}.jsonl").open("x") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        if bool(totals["foreign"]) != (key == "C0"):
            raise RuntimeError(f"Isolation check failed for {name} {key}")
        result["configs"][key] = {"total": totals, "by_tenant": {
            t: metrics([r for r in rows if r["tenant"] == t]) for t in sorted({r["tenant"] for r in rows})}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing public files")
    args = parser.parse_args()
    for filename in SOURCES:
        verified(Path("data") / filename, args.download)
    start = datetime.now(timezone.utc)
    out = Path("results/validation") / start.strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    print(out, flush=True)
    model = make_embedder({"kind": "sentence-transformers", "model": "BAAI/bge-small-en-v1.5"})
    info = {"started_utc": start.isoformat(), "sources": SOURCES, "model": model.name,
            "python": platform.python_version(), "packages": {k: version(k) for k in
            ("sentence-transformers", "torch", "psycopg")}, "modes": MODES,
            "top_k": 4, "words": 80, "overlap": 20, "squad_seed": 42}
    for name in ("PrivacyQA", "SQuAD"):
        info[name] = evaluate(name, model, out)
    info["finished_utc"] = datetime.now(timezone.utc).isoformat()
    info["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob("*.jsonl")}
    (out / "summary.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
