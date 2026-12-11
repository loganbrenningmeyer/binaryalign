#!/usr/bin/env bash
set -euo pipefail
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
cd "$(dirname "$0")/.."
exec "${BINARYALIGN_PYTHON:-python}" -m binaryalign.training.evaluate_partner_count --config configs/partner_count.yml "$@"
