#!/bin/bash
# Export gpt_trainstation DCP checkpoints as Hugging Face Qwen3 models (for
# SGLang) and check logit parity with the torchtitan model on the GPU.
# RUNS: space-separated "run:step:max_context_length" under $WORK/runs.
#SBATCH -J export-hf
#SBATCH -o %x.%j.out
#SBATCH -p devel
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:30:00

set -euo pipefail
echo "host=$(hostname -s) job=$SLURM_JOB_ID start=$(date -Is)"
source "$WORK/envs/evals/bin/activate"
cd "$HOME/torchtitan"
export TRITON_CACHE_DIR="$TMPDIR/triton" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
for spec in $RUNS; do
    IFS=: read -r run step ctx <<< "$spec"
    python scripts/gpt_trainstation/export_hf_qwen3.py \
        "$WORK/runs/$run/checkpoint/step-$step" "$WORK/runs/$run/hf" \
        --tokenizer assets/hf/kimi-k3-d1 --eos_id 162476 \
        --max_context_length "$ctx" --verify
    du -sh "$WORK/runs/$run/hf"
done
echo "done $(date -Is)"
