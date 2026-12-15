#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
mkdir -p results
echo "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9  data/dev-v1.1.json" | sha256sum -c -
python -m tests.smoke_test
python -m tests.validation_test
python -m tests.completion_test
python -m tests.adapter_test
python -m tests.pg_test
python -m tests.pilot
