# Source from Bash in rag-experiments/ after setup.
unset MTRAG_PG_DSN
[[ -r .env ]] || { echo "Missing rag-experiments/.env. Run setup.sh or restore the database password." >&2; return 1; }
source .venv/bin/activate || return 1
THESIS_PASSWORD=$(sed -n 's/^THESIS_PASSWORD=//p' .env)
[[ $THESIS_PASSWORD =~ ^[a-f0-9]{48}$ ]] || { echo "Missing lab password. Run setup.sh" >&2; return 1; }
export MTRAG_PG_DSN="postgresql://postgres:${THESIS_PASSWORD}@127.0.0.1:55433/postgres"
export OLLAMA_HOST=127.0.0.1:11435 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
