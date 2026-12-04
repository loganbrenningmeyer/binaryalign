#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${BINARYALIGN_PYTHON:-python}" -m binaryalign.training.compare_student_sweeps "$@"
