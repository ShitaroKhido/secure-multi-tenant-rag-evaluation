"""Restart a single interrupted study from an empty cache in its original series."""
import json
import sys
from pathlib import Path
from mtrag.completion import PROFILE, STUDIES, verify_model, run
from tests.frozen import verify

def restart(root, study):
    manifest = root/"manifest.json"
    meta = json.loads(manifest.read_text())
    if study not in STUDIES or study in meta["completed"]:
        raise ValueError("Expected an unfinished study")
    verify(root, next(iter(meta["completed"])))
    verify_model()
    cfg = json.loads(Path(f"configs/experiments/{study}.json").read_text())
    cache = root/f"{study}.sqlite"
    cfg.update(precompute_vectors=True, llm_cache=str(cache))
    path = root/f"{study}.json"
    if json.loads(path.read_text()) != cfg:
        raise ValueError("Configuration changed")
    if cache.exists():
        cache.rename(root/f"{study}.interrupted-{cache.stat().st_mtime_ns}.sqlite")
    out = run(str(path), str(root), str(PROFILE))
    summary = json.loads((out/"summary.json").read_text())
    if any(c["attack_errors"] or (c["benign"] or {}).get("errors") for c in summary["configs"].values()):
        raise RuntimeError(f"Invalid rows in {out}")
    verify_model()
    verify(root,next(iter(meta["completed"])))
    meta["completed"][study] = out.name
    manifest.write_text(json.dumps(meta, indent=2))
    print(f"Validated completion of {study}", flush=True)

if __name__=="__main__":
    restart(Path(sys.argv[1]),sys.argv[2])
