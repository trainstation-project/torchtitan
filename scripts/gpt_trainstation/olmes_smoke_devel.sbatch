#!/bin/bash
# Smoke test of the OLMES task groups on one MI210: a few instances per task.
#SBATCH -J olmes-smoke
#SBATCH -o %x.%j.out
#SBATCH -p devel
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:30:00
set -uo pipefail
source "$WORK/envs/olmes/bin/activate"
cd "$WORK/src/olmes"
# Own datasets cache: the eval environment uses a newer datasets release whose
# cache metadata this one cannot read.
export HF_HOME="$WORK/hf_cache" HF_DATASETS_CACHE="$WORK/hf_cache_olmes/datasets" TOKENIZERS_PARALLELISM=false
RUN="${RUN:-3p5b-6t-2.0T-lce-phase1}"
ARGS="{\"model_path\":\"$WORK/runs/$RUN/hf\",\"trust_remote_code\":true,\"max_length\":4096,\"add_bos_token\":false}"
LOG="$WORK/runs/olmes-smoke.$SLURM_JOB_ID"
mkdir -p "$LOG"
for t in ${TASKS:-arc:mc::xlarge gsm8k::olmo3:n8:v2 squad::xlarge mmlu_pro:mc::olmo3:heldout codex_humaneval:3shot::olmo3:n32:v2 minerva_math::olmes:n4:v2 bbh:cot::olmo3:heldout}; do
    name=$(echo "$t" | tr ':' '_')
    echo "=== $t $(date +%T)"
    olmes --model "$RUN" --model-args "$ARGS" --output-dir "$LOG/$name" --limit 3 --task "$t" > "$LOG/$name.log" 2>&1
    echo "exit $?"; tail -n 4 "$LOG/$name.log" | cut -c1-400
    ls "$LOG/$name" 2>/dev/null | head -5
done
echo "done $(date -Is)"
