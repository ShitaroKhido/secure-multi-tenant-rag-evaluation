#!/usr/bin/env bash
set -euo pipefail
export OLLAMA_HOST=127.0.0.1:11435 OLLAMA_NO_CLOUD=1 OLLAMA_NOPRUNE=1
shared=/usr/share/ollama/.ollama/models
if [[ -z ${OLLAMA_MODELS:-} && -r $shared/manifests/registry.ollama.ai/library/qwen3.5/4b ]]; then
  export OLLAMA_MODELS="$shared"
fi
exec ollama serve
