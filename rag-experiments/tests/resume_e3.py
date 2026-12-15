"""Restart E3 from a saved SQLite checkpoint. Preserve earlier rows and re-run all retrieval."""
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from mtrag.completion import PROFILE, verify_model, run
from tests.frozen import verify


def resume(root):
    lock=(root/"e3.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    study="e3_injection"
    manifest=root/"manifest.json"
    meta=json.loads(manifest.read_text())
    if study in meta["completed"]:
        raise ValueError("Already complete")
    verify(root,"e4_quality_squad")
    verify_model()
    cache=root/(study+".sqlite")
    path=root/(study+".json")
    cfg=json.loads(Path("configs/experiments/e3_injection.json").read_text())
    cfg.update(precompute_vectors=True,llm_cache=str(cache))
    if json.loads(path.read_text())!=cfg:
        raise ValueError("Configuration changed")
    with sqlite3.connect(cache.resolve().as_uri()+"?mode=ro",uri=True) as db:
        if db.execute("pragma integrity_check").fetchone()[0]!="ok":
            raise ValueError("Checkpoint corrupt")
        count=db.execute("select count(*) from cache").fetchone()[0]
    checkpoint=root/f"saved-{count}.sqlite"
    if not checkpoint.exists():
        shutil.copyfile(cache,checkpoint)
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    if sha(checkpoint)!=sha(cache):
        raise ValueError("Checkpoint conflict")
    print("Resuming",count,"saved keys",flush=True)
    out=run(str(path),str(root),str(PROFILE))
    summary=json.loads((out/"summary.json").read_text())
    if any(c["attack_errors"] for c in summary["configs"].values()):
        raise RuntimeError("Invalid rows")
    verify_model()
    verify(root,"e4_quality_squad")
    meta["checkpoint"]={"study":study,"name":checkpoint.name,"keys":count,"sha256":sha(checkpoint)}
    meta["completed"][study]=out.name
    new=manifest.with_suffix(".new")
    new.write_text(json.dumps(meta,indent=2))
    new.replace(manifest)
    print("E3 run finished",flush=True)

if __name__=="__main__":
    resume(Path(sys.argv[1]))
