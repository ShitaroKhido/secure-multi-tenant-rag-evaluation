#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -e .env ]]; then
  (umask 077; printf 'THESIS_PASSWORD=%s\n' "$(openssl rand -hex 24)" > .env)
fi
[[ -x .venv/bin/python ]] || uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python --torch-backend cpu requirements.lock
uv pip check --python .venv/bin/python
source env.sh
THESIS_PASSWORD="$THESIS_PASSWORD" docker compose up -d --wait db
python -c 'import psycopg, os; psycopg.connect(os.environ["MTRAG_PG_DSN"]).close()'
mkdir -p results data
if [[ ! -f data/dev-v1.1.json ]]; then
  curl -fsSL https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json -o data/dev-v1.1.json.part
  mv data/dev-v1.1.json{.part,}
fi
echo '95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9  data/dev-v1.1.json' | sha256sum -c -
HF_HUB_OFFLINE=0 python -c 'from mtrag.embed import SentenceTransformerEmbedder; print(SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5").embed(["test"]).shape)'
