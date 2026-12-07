#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    printf 'Usage inside the public Halo Hopper image: bash %s SCRATCH_DIR [--smoke]\n' "$0"
    exit 0
fi
if (( $# < 1 || $# > 2 )) || [[ -n ${2:-} && $2 != --smoke ]]; then
    printf 'Pass a writable scratch directory outside the checkout and optionally --smoke. See --help.\n' >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mkdir -p -- "$1"
run_root=$(cd -- "$1" && pwd)
export HF_HOME=${HF_HOME:-"$run_root/hf"}
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export TMPDIR="$run_root/tmp"
mkdir -p -- "$TMPDIR"

exec 9>"$run_root/.neso-sft.lock"
if ! flock -n 9; then
    printf 'Another Neso SFT run is using %s.\n' "$run_root" >&2
    exit 1
fi

dataset="$run_root/train-data"
output="$run_root/training-run"
train_flags=()
if [[ ${2:-} == --smoke ]]; then
    output="$run_root/rehearsal-training"
    train_flags+=(--smoke)
fi
python "$script_dir/prepare_neso_sft.py" "$dataset" --download
exec torchrun --standalone --nproc_per_node=1 \
    "$script_dir/train_neso_sft.py" "$dataset" "$output" "${train_flags[@]}"
