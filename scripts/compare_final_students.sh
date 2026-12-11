#!/usr/bin/env bash
set -euo pipefail
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8

cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${BINARYALIGN_PYTHON:-python}" -m binaryalign.training.compare_final_students "$@"
