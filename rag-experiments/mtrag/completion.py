"""Run the frozen synthetic and public generation comparisons, never for timing."""
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

from .run import run

STUDIES = ("e7_defence_depth", "e4_quality_synthetic", "e4_quality_squad", "e3_injection")
PROFILE = Path("configs/profiles/llm_local.json")
MODEL_DIGEST = "d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04"


def verify_model():
    profile = json.loads(PROFILE.read_text())
    if profile != dict(kind="ollama", model="qwen3.5:4b", base_url="http://127.0.0.1:11435",
                       temperature=0.0, think=False):
        raise ValueError("Expected the frozen local model profile")
    with urlopen(profile["base_url"] + "/api/tags", timeout=10) as response:
        models = json.load(response)["models"]
    if not any(m["name"] == profile["model"] and m["digest"] == MODEL_DIGEST for m in models):
        raise ValueError("Unexpected local model digest")


def main():
    verify_model()
    root = Path("results") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ_generation")
    root.mkdir(parents=True)
    print(root, flush=True)
    files = [*Path("mtrag").glob("*.py"), PROFILE, Path("requirements.lock")]
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    meta = {"digest": MODEL_DIGEST, "hashes": hashes, "completed": {}}
    for study in STUDIES:
        verify_model()
        cfg = json.loads(Path(f"configs/experiments/{study}.json").read_text())
        # One empty cache per study. The cache key includes the exact context and seed.
        cfg.update(precompute_vectors=True, llm_cache=str(root/f"{study}.sqlite"))
        path = root / f"{study}.json"
        path.write_text(json.dumps(cfg, indent=2))
        out = run(str(path), str(root), str(PROFILE))
        summary = json.loads((out/"summary.json").read_text())
        if any(c["attack_errors"] or (c["benign"] or {}).get("errors") for c in summary["configs"].values()):
            raise RuntimeError(f"Invalid rows in {out}")
        verify_model()
        meta["completed"][study] = out.name
        (root/"manifest.json").write_text(json.dumps(meta, indent=2))
        print(f"Validated completion of {study}", flush=True)


if __name__ == "__main__":
    main()
