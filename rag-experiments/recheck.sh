#!/usr/bin/env bash
# Reconstruct the published aggregates from local evidence. No service or network required.
set -euo pipefail
cd "$(dirname "$0")"
python=.venv/bin/python
root=results/20261214T112925428847Z_generation
browser=results/20261214T113417188578Z_demo
public=results/validation/20261214T070936564839Z
pilot=results/validation/20261214T071137475611Z_public_pilot__llm_local
verify_report() {
    local file="$1"
    shift
    "$python" -m "$@" | diff --brief "../validation/$file" -
    printf 'Verified %s\n' "$file"
}
verify_report e1-e2.json mtrag.audit results/20261214T071555393205Z_e1_e2_retrieval
verify_report public-checks.json tests.public_results "$public" "$pilot"
cmp "$public/summary.json" ../validation/public-retrieval.json
verify_report e5.json mtrag.evaluate e5 results/20261214T08*_e5_overhead
verify_report e6.json mtrag.evaluate e6 results/20261214T111759200545Z_e6_scale
"$python" -m tests.browser_policy "$browser"
cmp "$browser/events.jsonl" ../validation/browser-events.jsonl
cmp "$browser/verified.json" ../validation/browser.json
echo 'Verified browser evidence'
verify_report e7.json tests.frozen e7_defence_depth "$root"
verify_report e4-synthetic.json tests.frozen e4_quality_synthetic "$root"
verify_report e4-squad.json tests.frozen e4_quality_squad "$root"
verify_report review.json tests.answer_review "$root"
verify_report e3.json tests.frozen e3_injection "$root"
verify_report checkpoint.json tests.recovered "$root"
verify_report policy-values.json tests.policy_values "$root"
verify_report sensitivity.json tests.interpretation "$root"
cmp "$root/manifest.json" ../validation/generation-manifest.json
if [[ "${1:-}" == "--reencode" ]]; then
    export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
    verify_report scale-reference.json tests.scale_reference results/20261214T111759200545Z_e6_scale
fi
echo 'All requested comparisons matched.'
