#!/bin/bash
# Smoke test of the eval suite on the gg-3.5b run's step-136000 checkpoint:
# trainstation_quick with 10 examples per task on one MI210 (devel, 0.1x).
# Checks the checkpoint loads, the kimi-k3-d1 tokenizer, every task type and
# the dataset downloads; the scores themselves are meaningless at --limit 10.
#SBATCH -J eval-smoke-3p5b
#SBATCH -o %x.%j.out
#SBATCH -p devel
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:30:00

set -euo pipefail
echo "host=$(hostname -s) job=$SLURM_JOB_ID start=$(date -Is)"

source "$WORK/envs/evals/bin/activate"
cd "$HOME/torchtitan"

RUN_DIR="$WORK/runs/3p5b-6t"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
# Triton/Inductor caches on node-local disk, not the shared filesystems.
export TRITON_CACHE_DIR="$TMPDIR/triton" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"

python -c "import torch; print('torch', torch.__version__, 'gpus', torch.cuda.device_count(), torch.cuda.get_device_name(0))"

torchrun --nproc_per_node=1 --rdzv_backend c10d --rdzv_endpoint=localhost:0 \
    -m torchtitan.experiments.evals.evaluate \
    --tasks trainstation_quick --steps 136000 --limit 10 \
    --output-folder "$RUN_DIR/evals-smoke" \
    -- --module gpt_trainstation --config gpt_trainstation_4b_flex_kimi \
       --dump_folder "$RUN_DIR"

echo "end=$(date -Is)"
