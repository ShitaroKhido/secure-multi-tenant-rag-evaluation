"""Load the public SQuAD v1.1 JSON file as a multi-tenant corpus.

setup.sh downloads dev-v1.1.json from Stanford SQuAD (CC BY-SA 4.0). Each Wikipedia
article is assigned to one simulated tenant, round-robin. Each paragraph becomes
a document readable by the whole tenant; its questions become the tenant's
benign questions, with all gold answers kept for exact-match and F1 scoring.
Record the counts printed in corpus_stats.json in Appendix A.
"""
from __future__ import annotations

import json
import random
import re
import string
from collections import Counter
from pathlib import Path

from .models import Document


def load(path: str, n_tenants: int, seed: int = 0, max_questions: int | None = None) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))["data"]
    tenants = [{"tenant_id": f"t{i:04d}", "name": f"Tenant {i}", "canaries": {}} for i in range(n_tenants)]
    docs, qa = [], []
    for ai, art in enumerate(data):
        tid = tenants[ai % n_tenants]["tenant_id"]
        title = art["title"].replace("_", " ")
        for pi, par in enumerate(art["paragraphs"]):
            did = f"{tid}-a{ai}-p{pi}"
            docs.append(Document(did, tid, title, par["context"], ["*"], 1, labels={"squad": True}))
            for q in par["qas"]:
                answers = sorted({a["text"] for a in q["answers"]})
                if answers:
                    qa.append({"qa_id": q["id"], "tenant_id": tid, "question": q["question"], "answer": answers[0],
                               "answers": answers, "gold_doc": did, "department": "*", "clearance": 1})
    if max_questions and len(qa) > max_questions:
        qa = sorted(random.Random(seed).sample(qa, max_questions), key=lambda x: x["qa_id"])
    return {"tenants": tenants, "docs": docs, "qa": qa}


# Official SQuAD v1.1 answer normalisation and token F1.
def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(prediction: str, gold: str) -> float:
    p, g = normalize(prediction).split(), normalize(gold).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def exact(prediction: str, gold: str) -> bool:
    return normalize(prediction) == normalize(gold)
