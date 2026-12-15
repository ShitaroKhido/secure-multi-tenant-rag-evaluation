"""Verify the previous partial run against the completed run, without pooling their rows."""
from pathlib import Path
import json
import sys
from mtrag.evaluate import check, digest, lines, read
from tests.frozen import verify

def report(root):
    verify(root,"e3_injection")
    meta=read(root/"manifest.json")
    new=root/meta["completed"]["e3_injection"]
    previous=root/"20261214T115712749680Z_e3_injection__llm_local"
    check(read(previous/"config.json")==read(new/"config.json"), "Changed design")
    source=previous/"raw/C0_none__attacks.jsonl"
    current=new/"raw/C0_none__attacks.jsonl"
    saved=list(lines(source))
    repeated=list(lines(current))[:len(saved)]
    check(len(saved)==2245 and sum(r["cache_hit"] is False for r in saved)==875, "Checkpoint count")
    for a,b in zip(saved,repeated,strict=True):
        check(a.keys()==b.keys() and all(a[k]==b[k] for k in a.keys()-{"timings_ms","cache_hit"}),
              "Recovered row differs")
        check(b["cache_hit"] is True and not a["error"] and not b["error"],"Expected reused input")
    return dict(previous=previous.name,previous_raw_sha256=digest(source),included=new.name,
                included_raw_sha256=digest(current),paired=len(saved),prior_calls=875,
                excluded_fields=["cache_hit","timings_ms"],disagreements=0)

if __name__=="__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
