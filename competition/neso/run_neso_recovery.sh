#!/usr/bin/env bash
# Run the two Ministral training stages inside the Halo 1.3.0 Hopper image.
set -euo pipefail
umask 077

if [[ ${1:-} == --help ]]; then
    printf 'Usage: bash %s NEW_SCRATCH_DIRECTORY\n' "$0"
    printf 'Expose two H100s. Allow about 1 TiB for data and checkpoints. See competition/SUBMISSION.md.\n'
    exit 0
fi
if (( $# != 1 )) || [[ -z $1 || $1 == -* ]]; then
    printf 'Pass a new directory outside the checkout. See --help.\n' >&2
    exit 2
fi

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
checkout=$(cd -- "$here/../.." && pwd -P)
run=$(realpath -m -- "$1")
if [[ $run == "$checkout" || $run == "$checkout/"* || -e $run ]]; then
    printf 'Choose a new scratch directory outside the checkout.\n' >&2
    exit 2
fi
python -c 'import torch
if torch.cuda.device_count() != 2:
    raise SystemExit("Expose exactly two GPUs for Neso recovery")'
mkdir -p -- "$(dirname -- "$run")"
mkdir -- "$run"
export PYTHONPATH="$checkout${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=${HF_HOME:-"$run/hf"}
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
export TMPDIR="$run/tmp"
mkdir -- "$TMPDIR"

# The first 80 prompts per capability came from the pilot. Keep that prefix when expanding the pool.
python "$here/prepare_neso_opd_general.py" --output "$run/pilot" --count-per-capability 80 \
    --source-cache "$run/source-cache"
python "$here/prepare_neso_opd_general.py" --output "$run/general" --count-per-capability 1686 \
    --max-prompt-tokens 4096 --pilot "$run/pilot" --source-cache "$run/source-cache"
(
    cd "$run/general"
    sha256sum -c <<'HASHES'
d59a3790d1b803fc35b883ed7e7a5a30bb72c5ca44d9b640f50dfd47e58ce058  general-prompts.jsonl
570ec217580c15685f773cea64c077c95d6a2c4965b1d2bb9d6e3bea928e02af  holdout-manifest.json
HASHES
)
python "$here/prepare_neso_sft.py" "$run/train-data" --download

# Preserve the single-rank prefix and resume AdamW on two FSDP ranks.
visible=${CUDA_VISIBLE_DEVICES:-0,1}
CUDA_VISIBLE_DEVICES="${visible%%,*}" torchrun --standalone --nproc_per_node=1 \
    "$here/train_neso_sft.py" "$run/train-data" "$run/single" --stop-at 50
python "$here/neso_sft_migration.py" "$run/single/checkpoint-50"
mkdir -- "$run/sft"
cp "$run/single/first-update.json" "$run/sft/"
torchrun --standalone --nproc_per_node=2 "$here/train_neso_sft.py" "$run/train-data" "$run/sft" \
    --migrate-checkpoint "$run/single/checkpoint-50" --stop-at 250

student="$run/sft/checkpoint-250"
python "$here/prepare_neso_opd_robotics.py" --dataset "$run/train-data" --checkpoint "$student" \
    --output "$run/robotics"
(
    cd "$run/robotics"
    echo '0b00c24a773025972537601f24c13de8025ad7eb2dae32c1cef13b78ac786f25  unseen.jsonl' | sha256sum -c -
)

# The rollout replica and the teacher use the second device in the same process.
python "$here/train_neso_opd.py" --student "$student" --general-prompts "$run/general/general-prompts.jsonl" \
    --robotics-data "$run/train-data" --robotics-rows "$run/robotics/unseen.jsonl" \
    --output "$run/mixed" --updates 500 --stop-at 75
printf 'SFT checkpoint %s\nRecovery checkpoint %s\n' "$student" "$run/mixed/checkpoint-75"
