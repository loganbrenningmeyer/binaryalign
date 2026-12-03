#!/usr/bin/env bash
# Run from the BinaryAlign training checkout in WSL.
set -euo pipefail

if [[ ${1:-} == --help || $# -gt 2 ]]; then
    echo "Usage: $0 [current.ckpt [candidate.ckpt]]"
    echo "Override the training interpreter with BINARYALIGN_PYTHON=/path/to/python."
    [[ ${1:-} == --help ]] && exit 0
    exit 2
fi

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
current=${1:-"$root/runs/all_langs/training/checkpoints/model-pretrain-step50000.ckpt"}
candidate=${2:-"$root/runs/multilingual_expanded/training/checkpoints/model-pretrain-step50000.ckpt"}
for file in "$current" "$candidate"; do
    if [[ ! -f "$file" ]]; then
        echo "Checkpoint missing: $file. Pass its WSL path (for example /mnt/c/...) as an argument." >&2
        exit 1
    fi
done

if [[ -n ${BINARYALIGN_PYTHON:-} ]]; then
    python=$BINARYALIGN_PYTHON
elif [[ -n ${VIRTUAL_ENV:-} || ( -n ${CONDA_PREFIX:-} && ${CONDA_DEFAULT_ENV:-} != base ) ]]; then
    python=$(command -v python)
elif command -v conda >/dev/null && python=$(conda run -n binaryalign python -c 'import sys; print(sys.executable)' 2>/dev/null); then
    :
else
    python=$(command -v python3 || command -v python)
fi
"$python" -c 'import torch, transformers, spacy; print("CUDA available:", torch.cuda.is_available())'

revision=436b15abe9e3e94118e4fa26dda7a32695611311
cache="$root/runs/reader-evaluation-tools"
checkout="$cache/$revision"
mkdir -p "$cache"
if [[ ! -d "$checkout" ]]; then
    stage=$(mktemp -d "$cache/.fetch-XXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    git -C "$stage" init --quiet
    git -C "$stage" fetch --quiet --depth 1 https://github.com/loganbrenningmeyer/babeling.git "$revision"
    git -C "$stage" checkout --quiet --detach FETCH_HEAD
    # WSL's GNU mv keeps concurrent launches from nesting one checkout in another.
    mv -T "$stage" "$checkout" || [[ -d "$checkout" ]]
fi
if [[ $(git -C "$checkout" rev-parse HEAD) != "$revision" ]]; then
    echo "Unexpected evaluator revision in $checkout" >&2
    exit 1
fi

"$python" -m pip install matplotlib modal 'pydantic>=2'
for model in en_core_web_sm fr_core_news_sm es_core_news_sm it_core_news_sm de_core_news_sm; do
    if ! "$python" -c 'import importlib.metadata as m, sys; sys.exit(m.version(sys.argv[1]) != "3.8.0")' "$model" 2>/dev/null; then
        "$python" -m pip install "https://github.com/explosion/spacy-models/releases/download/$model-3.8.0/$model-3.8.0-py3-none-any.whl"
    fi
done

out="$root/runs/reader-comparison-output"
"$python" "$checkout/testing/binaryalign/compare_reader_checkpoints.py" \
    --current "$current" --candidate "$candidate" --output "$out"
echo "Report: $out/report.md"
if command -v wslpath >/dev/null; then
    echo "Windows path: $(wslpath -w "$out/report.md")"
fi
