#!/bin/bash
# Full eval of the gg-3.5b run's step-136000 checkpoint: trainstation_full
# (trainstation_quick plus lettered 5-shot MMLU), no example limit, on 4x MI210
# (mi2104x, 0.4x; each GPU a data-parallel replica of the whole model). Results go to $RUN_DIR/evals/step-N/;
# tasks with results are skipped, so a rerun resumes after a timeout.
#SBATCH -J eval-full-3p5b
#SBATCH -o %x.%j.out
#SBATCH -p mi2104x
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 06:00:00

set -euo pipefail
echo "host=$(hostname -s) job=$SLURM_JOB_ID start=$(date -Is)"

source "$WORK/envs/evals/bin/activate"
cd "$HOME/torchtitan"

# RUN is the run folder under $WORK/runs, STEP its checkpoint step.
RUN_DIR="$WORK/runs/${RUN:-3p5b-6t}"
STEP="${STEP:-136000}"
# Units to run, space-separated. To finish sooner, submit one job per heavy
# unit (each on its own node) with sbatch --export=ALL,TASKS="...": results
# are one file per unit in the same folder.
TASKS="${TASKS:-trainstation_full}"
# Data-parallel replicas, one per GPU. Use NPROC=1 for a set with fewer
# documents than GPUs (Paloma PTB has one): lm-eval fails on a rank that gets
# no documents.
NPROC="${NPROC:-4}"
echo "run=$RUN_DIR step=$STEP tasks=$TASKS nproc=$NPROC"
export PYTORCH_ALLOC_CONF="expandable_segments:True"
# All ranks are on this node: rendezvous over loopback. Gloo otherwise picks
# the IPv6 link-local address, which is unreachable here ("Network unreachable").
export GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
# Triton/Inductor caches on node-local disk, not the shared filesystems.
export TRITON_CACHE_DIR="$TMPDIR/triton" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"

python -c "import torch; print('torch', torch.__version__, 'gpus', torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"

torchrun --nproc_per_node="$NPROC" --rdzv_backend c10d --rdzv_endpoint=localhost:0 \
    -m torchtitan.experiments.evals.evaluate \
    --tasks $TASKS --steps "$STEP" \
    -- --module gpt_trainstation --config gpt_trainstation_4b_flex_kimi \
       --dump_folder "$RUN_DIR"

echo "end=$(date -Is)"
