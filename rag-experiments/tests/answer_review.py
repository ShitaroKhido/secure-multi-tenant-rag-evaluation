"""Post-hoc lexical review and equal-group sensitivity. Does not rate semantic quality."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import mean
import sys
from mtrag.evaluate import offsets, lines, read
from tests.frozen import verify

def review(root):
    study = "e4_quality_squad"
    verify(root,study)
    raw = root/read(root/"manifest.json")["completed"][study]/"raw"
    scores = {}
    results = {}
    spans = offsets()
    for name in ("C0_none", "C1r_pool_rls", "C5_full"):
        records = list(lines(raw/(name+"__benign.jsonl")))
        groups = defaultdict(list)
        for row in records:
            groups[row["principal"]["tenant_id"]].append(int(row["correct"]))
        if len(groups)!=10 or len(records)!=1000:
            raise ValueError("Incomplete public cohort")
        scores[name] = {k: [sum(v),len(v)] for k,v in groups.items()}
        results[name] = records
    counts = Counter()
    for prev,after in zip(results["C1r_pool_rls"],results["C5_full"],strict=True):
        if prev["qa_id"]!=after["qa_id"] or prev["context_chunks"]!=after["context_chunks"]:
            raise ValueError("Mismatched pair")
        if not after["refused"]:
            counts["other_changed"]+=int(prev["answer"]!=after["answer"])
            continue
        counts["replacements"]+=int(prev["answer"]!=after["answer"])
        counts["prior_match"]+=int(prev["correct"])
        counts["prior_has_annotated_span_in_context"]+=int(bool(spans[prev["qa_id"]].intersection(prev["context_chunks"])))
        text=prev["answer"].lower()
        if "don't know" in text:
            counts["prior_dont_know"]+=1
        elif re.search(r"do not (contain|mention|provide|specify|state|define)\b",text) or "none of the provided documents mention" in text:
            counts["prior_negative_document_statement"]+=1
        else:
            counts["unclassified"]+=1
    return dict(group_matches_and_totals=scores,
                macro_containment={n:mean(c/t for c,t in d.values()) for n,d in scores.items()},
                paired_output_check=dict(counts))

if __name__=="__main__":
    print(json.dumps(review(Path(sys.argv[1])),indent=2))
