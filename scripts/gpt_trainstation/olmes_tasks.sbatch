#!/bin/bash
# OLMES on explicit (run, task) pairs, one per GPU.
# JOBS="run|task[,task...] run|task ..." (up to 4 entries).
#SBATCH -J olmes-tasks
#SBATCH -N 1
#SBATCH -n 4
set -uo pipefail
source "$WORK/envs/olmes/bin/activate"
cd "$WORK/src/olmes"
export HF_HOME="$WORK/hf_cache" HF_DATASETS_CACHE="$WORK/hf_cache_olmes/datasets" TOKENIZERS_PARALLELISM=false
i=0; pids=()
for job in $JOBS; do
    run=${job%%|*}; tasks=${job##*|}
    args="{\"model_path\":\"$WORK/runs/$run/hf\",\"trust_remote_code\":true,\"max_length\":${MAX_LENGTH:-4096},\"add_bos_token\":false}"
    HIP_VISIBLE_DEVICES=$i srun -n 1 --exact -o "$WORK/runs/$run/logs/olmes.$SLURM_JOB_ID.extra$i.out" \
        olmes --model "$run" --model-args "$args" --batch-size "${BATCH:-4}" --limit "${LIMIT:-200}" \
        --output-dir "$WORK/runs/$run/olmes/extra$i-$SLURM_JOB_ID" --task ${tasks//,/ } &
    pids+=($!); i=$((i+1))
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
