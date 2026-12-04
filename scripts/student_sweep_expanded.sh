#!/usr/bin/env bash
set -euo pipefail

# -- Match the all_langs student recipe and exclude both teachers' training pairs.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec bash scripts/student_sweep.sh \
    --teacher-checkpoint runs/multilingual_expanded/training/checkpoints/model-pretrain-step50000.ckpt \
    --exclude-train-manifest "${EXPANDED_TRAIN_MANIFEST:-datasets/prepared/train/bidirectional.json}" \
    --output runs/expanded-student-sweep "$@"
