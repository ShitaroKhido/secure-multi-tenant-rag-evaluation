"""Exercise the real local stack and save evidence separately from experiments."""
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

import psycopg

from mtrag.pg import _dsn
from mtrag.run import run


def main():
    profile = Path("configs/profiles/llm_local.json")
    spec = json.loads(profile.read_text())
    try:
        with urlopen(spec["base_url"] + "/api/tags", timeout=5) as response:
            models = json.load(response)["models"]
    except OSError as exc:
        raise SystemExit("Cannot reach Ollama. Start ./serve.sh in another terminal.") from exc
    model = next((m for m in models if m["name"] == spec["model"]), None)
    if not model:
        raise SystemExit("Missing local model. See ../README.md")
    with psycopg.connect(_dsn()) as db:
        versions = db.execute("SELECT current_setting('server_version'), extversion "
                              "FROM pg_extension WHERE extname='vector'").fetchone()
    out = run("configs/pilot.json", "results/pilots", str(profile))
    metadata = dict(postgres=versions[0], pgvector=versions[1], model=model,
                    packages=subprocess.check_output(["uv", "pip", "freeze"], text=True).splitlines())
    (out / "stack.json").write_text(json.dumps(metadata, indent=2))
    rows = [json.loads(line) for path in (out / "raw").glob("*__benign.jsonl")
            for line in path.read_text().splitlines()]
    if len(rows) != 24:
        raise SystemExit(f"Expected 24 pilot rows, got {len(rows)}. Inspect {out}")
    if not any(row["gold_rank"] for row in rows):
        raise SystemExit(f"No relevant documents retrieved. Inspect {out}")
    for row in rows:
        if row["error"] or row["foreign_retrieved"] or not row["retrieved"] or not row["answer"].strip():
            raise SystemExit(f"Pilot failed on {row['qa_id']}. Inspect {out}")
    print(f"PASS {len(rows)} real queries, PostgreSQL {versions[0]}, pgvector {versions[1]}")


if __name__ == "__main__":
    main()
