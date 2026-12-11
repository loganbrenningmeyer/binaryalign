#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec "${BINARYALIGN_PYTHON:-python}" -m binaryalign.training.evaluate_partner_count --config configs/partner_count.yml "$@"
