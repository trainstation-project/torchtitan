#!/bin/bash
# Convert released Hugging Face baselines to torchtitan DCP checkpoints for
# the eval harness. CPU only, so it goes to devel. Each model lands at
# $WORK/runs/baselines/<name>/checkpoint/step-1; the downloaded safetensors
# are removed after a successful conversion (the tokenizer files are kept).
#SBATCH -J baseline-convert
#SBATCH -o %x.%j.out
#SBATCH -p devel
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:30:00

set -euo pipefail
echo "host=$(hostname -s) job=$SLURM_JOB_ID start=$(date -Is)"
source "$WORK/envs/evals/bin/activate"
cd "$HOME/torchtitan"
export HIP_VISIBLE_DEVICES=

convert() {  # name module flavor
    local src="$WORK/models/$1" dst="$WORK/runs/baselines/$1/checkpoint/step-1"
    if [ -f "$dst/.metadata" ]; then echo "$1 already converted"; return; fi
    mkdir -p "$(dirname "$dst")"
    python scripts/checkpoint_conversion/convert_from_hf.py "$src" "$dst" \
        --model_name "$2" --model_flavor "$3"
    test -f "$dst/.metadata"
    rm -f "$src"/*.safetensors
    du -sh "$dst"
}
convert Qwen3-4B-Base qwen3 4B
convert Qwen3-1.7B-Base qwen3 1.7B
convert Llama-3.2-3B llama3 3B
echo "done $(date -Is)"
