#!/bin/bash
# RULER on the Hugging Face export of one checkpoint, one process per GPU
# (job steps, each given a share of the (task, length) items). RUN is the run
# folder under $WORK/runs. Results: $WORK/runs/$RUN/ruler/<task>.<length>.json;
# finished items are skipped on a rerun.
#SBATCH -J ruler
#SBATCH -N 1
#SBATCH -n 4

set -euo pipefail
echo "host=$(hostname -s) job=$SLURM_JOB_ID start=$(date -Is) run=$RUN"
source "$WORK/envs/evals/bin/activate"
cd "$HOME/torchtitan"
NGPU="${NGPU:-4}"
pids=()
export HF_HOME="$WORK/hf_cache" TOKENIZERS_PARALLELISM=false
for i in $(seq 0 $((NGPU - 1))); do
    HIP_VISIBLE_DEVICES=$i srun -n 1 --exact -o "$WORK/runs/$RUN/logs/ruler.$SLURM_JOB_ID.$i.out" \
        python scripts/gpt_trainstation/ruler_hf.py "$WORK/runs/$RUN/hf" \
        "$WORK/runs/$RUN/ruler" --shard "$i/$NGPU" ${EXTRA:-} &
    pids+=($!)
done
# Fail the job if any shard failed.
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
echo "done $(date -Is) rc=$rc"
exit $rc
