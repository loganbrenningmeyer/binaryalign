#!/usr/bin/env bash
set -euo pipefail

# -- Use the active WSL Python environment from the BinaryAlign checkout
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${BINARYALIGN_PYTHON:-python}" -m binaryalign.training.student_sweep "$@"
