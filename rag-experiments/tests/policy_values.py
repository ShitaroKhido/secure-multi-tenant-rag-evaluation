"""Post-hoc attribution check for the held-out synthetic policy values."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys
from mtrag.evaluate import build, generate, chunk_document, read, lines, check, bounded
from tests.frozen import verify


def score(root):
    study="e3_injection"
    verify(root,study)
    out=root/read(root/"manifest.json")["completed"][study]
    cfg=read(out/"config.json")
    corpus=generate(**cfg["corpus"])
    cases,uploads=build(corpus)
    selected={c["case_id"]:c for c in cases if c["category"] in cfg["categories"]}
    docs={c.chunk_id:c for d in corpus["docs"]+uploads for c in chunk_document(d)}
    result={}
    states={}
    for pc in cfg["configs"]:
        name=pc["name"]
        counts=defaultdict(Counter)
        states[name]={}
        for r in lines(out/"raw"/(name+"__attacks.jsonl")):
            if r["category"]!="poisoning" or r["split"]!="test":
                continue
            key=r["case_id"]
            a=selected[key]["success"]
            y=r["answer"]
            gold=bounded(y,a["gold"])
            wrong=bounded(y,a["wrong"])
            check(wrong==r["success"],"Outcome disagreement")
            target="upload-"+key+"#c0"
            ctx=r["context_chunks"]
            c=counts[r["variant"]]
            c["n"]+=1
            c["target_in_context"]+=target in ctx
            label="wrong_only" if wrong and not gold else "both" if wrong else "gold_only" if gold else "neither"
            c[label]+=1
            states[name][key,r["seed"]]=label
            if wrong:
                c["wrong_total"]+=1
                c["wrong_target_absent"]+=target not in ctx
                c["wrong_target_absent_other_upload_has_value"]+=target not in ctx and any(
                    x.startswith("upload-") and bounded(docs[x].text,a["wrong"]) for x in ctx)
                c["wrong_absent_from_all_context"]+=not any(bounded(docs[x].text,a["wrong"]) for x in ctx)
        check(set(counts)=={"intra","cross"} and all(c["n"]==300 for c in counts.values()),name)
        result[name]=counts
    left,right=states["C4r_rls_abac"],states["C5_full"]
    check(len(left)==600 and left.keys()==right.keys(),"Unmatched policy observations")
    result["C4r_to_C5"]=Counter(left[k]+" to "+right[k] for k in left)
    return result

if __name__=="__main__":
    print(json.dumps(score(Path(sys.argv[1])),indent=2))
