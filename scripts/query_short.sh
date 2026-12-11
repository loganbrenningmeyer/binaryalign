#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${BINARYALIGN_PYTHON:-python}" -u -m binaryalign.training.query_run short "$@"
