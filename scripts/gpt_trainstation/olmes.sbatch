#!/bin/bash
# OLMES (Olmo 3 base suites) on the Hugging Face export of one checkpoint.
# RUN is the run folder under $WORK/runs. Four GPUs, each running a list of
# olmes calls one after the other; the slow Minerva MATH subjects are spread
# over the GPUs. Multiple choice runs on full test sets; generation tasks on
# $LIMIT questions each. Results: $WORK/runs/$RUN/olmes/<group>/.
#SBATCH -J olmes
#SBATCH -N 1
#SBATCH -n 4
set -uo pipefail
echo "host=$(hostname -s) job=$SLURM_JOB_ID start=$(date -Is) run=$RUN"
source "$WORK/envs/olmes/bin/activate"
cd "$WORK/src/olmes"
# Own datasets cache: the eval environment uses a newer datasets release whose
# cache metadata this one cannot read.
export HF_HOME="$WORK/hf_cache" HF_DATASETS_CACHE="$WORK/hf_cache_olmes/datasets" TOKENIZERS_PARALLELISM=false
export ARGS="{\"model_path\":\"$WORK/runs/$RUN/hf\",\"trust_remote_code\":true,\"max_length\":${MAX_LENGTH:-4096},\"add_bos_token\":false}"
export OUT="$WORK/runs/$RUN/olmes" L="--limit ${LIMIT:-200}" B="${BATCH:-4}" RUN
m() { echo "minerva_math_$1::olmes:n4:v2"; }
run() {  # run <group> <olmes args...>
    local group=$1; shift
    [ -f "$OUT/$group/metrics.json" ] && { echo "skip $group"; return 0; }
    olmes --model "$RUN" --model-args "$ARGS" --batch-size "$B" --output-dir "$OUT/$group" "$@"
}
export -f run m
gpu0='run mc --task olmo3:base:stem_qa_mc olmo3:base:nonstem_qa_mc && run minerva_a $L --task $(m algebra) $(m counting_and_probability) $(m geometry)'
gpu1='run gsm8k $L --task gsm8k::olmo3:n8:v2 && run minerva_b $L --task $(m intermediate_algebra) $(m number_theory)'
gpu2='run gsm_symbolic $L --task gsm_symbolic_all::olmo3:n8:v2'
gpu3='run gen_heldout $L --task olmo3:base:gen mmlu_pro:mc::olmo3:heldout bbh:cot::olmo3:heldout && run minerva_c $L --task $(m prealgebra) $(m precalculus)'
pids=()
for i in 0 1 2 3; do
    cmd="gpu$i"
    HIP_VISIBLE_DEVICES=$i srun -n 1 --exact -o "$WORK/runs/$RUN/logs/olmes.$SLURM_JOB_ID.gpu$i.out" bash -c "${!cmd}" &
    pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "done $(date -Is) rc=$rc"
exit $rc
