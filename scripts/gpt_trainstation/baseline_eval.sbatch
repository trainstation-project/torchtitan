#!/bin/bash
# Run the eval suite on a converted baseline (see baseline_convert_devel.sbatch)
# at a 4096-token context, like the trainstation runs it is compared with.
# Required: NAME (folder under $WORK/models and $WORK/runs/baselines), MODULE,
# CONFIG. Optional: TASKS, NPROC. Pass them with sbatch --export=ALL,...;
# partition and wallclock come from the sbatch command line.
#SBATCH -J baseline-eval
#SBATCH -o %x.%j.out
#SBATCH -N 1
#SBATCH -n 4

set -euo pipefail
echo "host=$(hostname -s) job=$SLURM_JOB_ID start=$(date -Is)"
source "$WORK/envs/evals/bin/activate"
cd "$HOME/torchtitan"

RUN_DIR="$WORK/runs/baselines/$NAME"
TASKS="${TASKS:-trainstation_full}"
# NPROC=1 for sets that fail on several ranks (Paloma PTB, OpenWebMath).
NPROC="${NPROC:-4}"
echo "name=$NAME module=$MODULE config=$CONFIG tasks=$TASKS nproc=$NPROC"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
export GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
export TRITON_CACHE_DIR="$TMPDIR/triton" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"

torchrun --nproc_per_node="$NPROC" --rdzv_backend c10d --rdzv_endpoint=localhost:0 \
    -m torchtitan.experiments.evals.evaluate \
    --tasks $TASKS --steps 1 \
    -- --module "$MODULE" --config "$CONFIG" \
       --dump_folder "$RUN_DIR" --hf_assets_path "$WORK/models/$NAME"
echo "done $(date -Is)"
