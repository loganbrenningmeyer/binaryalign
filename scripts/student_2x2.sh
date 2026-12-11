#!/usr/bin/env bash
set -euo pipefail
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8

# -- Use the active WSL training environment and repository-relative data paths.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${BINARYALIGN_PYTHON:-python}" -m binaryalign.training.student_2x2 "$@"
