#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/student_2x2.sh --continue-b --epochs 10 "$@"
