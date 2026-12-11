#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${BINARYALIGN_PYTHON:-python}" -m binaryalign.training.diagnose_missing_partners "$@"
