#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || ${1:-} == --help ]]; then
    echo "Usage: $0 /path/to/checkpoint [dataset] [VLMEvalKit options]"
    echo "Default dataset: MMBench_DEV_EN. Add --mode infer to skip scoring."
    exit 0
fi

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
model_path="$1"
shift
if [[ -d "$model_path" ]]; then
    model_path="$(cd -- "$model_path" && pwd)"
fi
dataset=MMBench_DEV_EN
if [[ $# -gt 0 && "$1" != --* ]]; then
    dataset="$1"
    shift
fi
export VEN_VL_MODEL_PATH="$model_path"
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" "$repo_dir/VLMEval/run.py" \
    --model VEN-VL-Qwen3-1.7B --data "$dataset" "$@"
