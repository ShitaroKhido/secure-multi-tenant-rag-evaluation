#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
./check.sh
source env.sh
E=configs/experiments
P=configs/profiles

# Retrieval-only (no LLM)
python -m mtrag.run $E/e1_e2_retrieval.json results
for i in 1 2 3; do python -m mtrag.run $E/e5_overhead.json results; done
python -m mtrag.scale $E/e6_scale.json results

# LLM experiments, once per model profile (default: local only)
for NAME in ${LLM_PROFILES:-local}; do
  LLM=$P/llm_$NAME.json
  if [ "$NAME" = api ] && grep -q SET-AFTER-PROVIDER-CHOICE "$LLM"; then
    echo "Configure $LLM first" >&2; exit 1
  fi
  python -m mtrag.run $E/e3_injection.json results --llm "$LLM"
  python -m mtrag.run $E/e4_quality_synthetic.json results --llm "$LLM"
  python -m mtrag.run $E/e4_quality_squad.json results --llm "$LLM"
  python -m mtrag.run $E/e7_defence_depth.json results --llm "$LLM"
done
echo "all experiments finished"
