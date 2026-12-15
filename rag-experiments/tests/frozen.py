"""Check source provenance and comparison names, then run the matching row audit."""
import argparse
import sqlite3
from hashlib import sha256
import json
from pathlib import Path


BASELINES = {"e7_defence_depth":"C1x_spoofable","e3_injection":"C4r_rls_abac",
             "e4_quality_synthetic":"C4r_rls_abac","e4_quality_squad":"C1r_pool_rls"}


def verify(root,study):
    manifest=json.loads((root/"manifest.json").read_text())
    files=[*Path("mtrag").glob("*.py"), Path("configs/profiles/llm_local.json"),Path("requirements.lock")]
    if {str(f):sha256(f.read_bytes()).hexdigest() for f in files} != manifest["hashes"]:
        raise ValueError("Generation implementation differs from frozen manifest")
    if sha256(Path("data/dev-v1.1.json").read_bytes()).hexdigest() != "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9":
        raise ValueError("Public file changed")
    path=root/manifest["completed"][study]
    if json.loads((path/"config.json").read_text())["configs"][1]["name"] != BASELINES[study]:
        raise ValueError("Incorrect baseline")


def audited_generation(root,study):
    from mtrag import evaluate
    checkpoint=json.loads((root/"manifest.json").read_text()).get("checkpoint")
    if not checkpoint or checkpoint["study"]!=study:
        return evaluate.generation(root,study)
    file=root/checkpoint["name"]
    if sha256(file.read_bytes()).hexdigest()!=checkpoint["sha256"]:
        raise ValueError("Checkpoint digest")
    with sqlite3.connect(file.resolve().as_uri()+"?mode=ro",uri=True) as db:
        saved=dict(db.execute("select k,answer from cache"))
    if len(saved)!=checkpoint["keys"]:
        raise ValueError("Wrong number of saved responses")
    # The original validator assumes a cold cache. Provide the exact initial key set
    # before its first lookup. Independently track keys actually requested.
    requested=set()
    original=evaluate.cache_check

    def warm_trace(row,pc,context,cache,seen,model):
        if not seen:
            if any(cache[k]!=answer for k,answer in saved.items()):
                raise ValueError("Recovered response changed")
            seen.update(saved)
        if not row["blocked_input"]:
            payload=[model,evaluate.SYSTEM_PROMPT,row["question"],[c.text for c in context],row["seed"]]
            requested.add(sha256(json.dumps(payload).encode()).hexdigest())
        original(row,pc,context,cache,seen,model)

    evaluate.cache_check=warm_trace
    try:
        report=evaluate.generation(root,study)
    finally:
        evaluate.cache_check=original
    if not saved.keys()<=requested:
        raise ValueError("Unused saved responses")
    report["checkpoint"]={"keys":len(saved),"unique_inputs":len(requested),
                          "new_calls":len(requested)-len(saved),"sha256":checkpoint["sha256"]}
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",choices=BASELINES)
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    verify(args.root,args.study)
    results=audited_generation(args.root,args.study)
    verify(args.root,args.study)
    print(json.dumps(results,indent=2,allow_nan=False))
