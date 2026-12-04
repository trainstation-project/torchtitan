#!/usr/bin/env bash
#SBATCH --job-name=decon-tokenize
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --output=decon-tokenize-%A_%a.log
#
# Decontaminate one group of JSONL shards against eval references, then tokenize
# it with the Kimi tokenizer into one Megatron dataset. One Slurm array task per
# line of a plan from plan_groups.py; inputs and outputs live in S3-compatible
# object storage and are moved with s5cmd.
#
# Per task, in a fresh directory under SCRATCH_DIR: download the group's shards
# -> decon detect --purify (removes whole contaminated documents) ->
# megatron_preprocess.py with KimiTokenizer -> megatron_merge.py -> upload
#   $OUTPUT_PREFIX/<group>.{bin,idx}          Megatron dataset (prefix .../<group>);
#                                             OUTPUT_PREFIX holds only these files
#   $METADATA_PREFIX/<group>/manifest.json    inputs, decon settings/removals,
#                                             tokenizer sha256s, counts, sha256s
#   $METADATA_PREFIX/<group>/reports/         decon contamination reports
#   $METADATA_PREFIX/<group>/_SUCCESS         written last; such groups are skipped,
#                                             so a failed array can just be resubmitted
#
# One-time setup:
#   - s5cmd: CoreWeave AI Object Storage needs virtual-hosted addressing, which
#     upstream s5cmd only uses for AWS/GCS endpoints; install the CoreWeave fork
#     (https://github.com/coreweave/s5cmd/releases), which uses it for cwobject.com
#     and cwlota.com.
#   - decon: cargo build --release --locked in a checkout of allenai/decon.
#   - Python env with torchtitan's requirements, transformers, tiktoken,
#     zstandard and huggingface_hub.
#   - Credentials: AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY (or AWS_PROFILE);
#     HF_TOKEN (or `hf auth login`) if the tokenizer repo is private.
#   - References, once (200-word chunks every 100 words of paloma and the
#     proof-pile-2 open-web-math validation split), then upload the directory:
#       python scripts/data/decon_tokenize/build_references.py \
#           --eval-root <dir with paloma/ and proof-pile-2/> --output-dir refs
#       s5cmd cp 'refs/*' s3://<bucket>/decon-refs-200-100/
#
# Usage, from the torchtitan root (the plan and repo must be on a shared FS):
#   export S3_ENDPOINT_URL=http://cwlota.com   # https://cwobject.com off-cluster
#   s5cmd --json ls 's3://<bucket>/dolma3/data/*' > listing.jsonl
#   python scripts/data/decon_tokenize/plan_groups.py --listing listing.jsonl \
#       --prefix s3://<bucket>/dolma3/data/ --output plan.jsonl \
#       --target-output-gb 100   # .bin GiB per group; check the first group's size
#   PLAN=$PWD/plan.jsonl OUTPUT_PREFIX=s3://<bucket>/dolma3-kimi \
#   METADATA_PREFIX=s3://<bucket>/dolma3-kimi-metadata \
#   REFERENCES=s3://<bucket>/decon-refs-200-100 TOKENIZER_REVISION=<commit> \
#   DECON_BIN=/path/to/decon \
#       sbatch --array=0-<N-1>%64 scripts/data/decon_tokenize/decon_tokenize.sbatch
#
# Environment (sbatch exports the submitting shell's environment):
#   PLAN, OUTPUT_PREFIX, METADATA_PREFIX, REFERENCES, S3_ENDPOINT_URL   required
#   REFERENCES          s3:// prefix, or a shared directory used in place, holding
#                       config.json and references/ from build_references.py
#   TOKENIZER_REPO      default trainstation-project/kimi-k3-d1
#   TOKENIZER_REVISION  default main; pin a commit so all tasks agree
#   TOKENIZER_DIR       use this local snapshot instead of downloading one
#   DECON_BIN           default decon (on PATH)
#   THRESHOLD           decon contamination score threshold, default 0.9
#   SCRATCH_DIR         per-task work directories go here, removed on exit; use
#                       fast node-local disk (or a shared mount). Needs ~2.5x the
#                       group's .bin size. Default /tmp
#   NUM_WORKERS         default: CPUs of the node
#   PYTHON              default python

set -euo pipefail

: "${PLAN:?}" "${OUTPUT_PREFIX:?}" "${METADATA_PREFIX:?}" "${REFERENCES:?}" "${S3_ENDPOINT_URL:?}"
TOKENIZER_REPO="${TOKENIZER_REPO:-trainstation-project/kimi-k3-d1}"
TOKENIZER_REVISION="${TOKENIZER_REVISION:-main}"
DECON_BIN="${DECON_BIN:-decon}"
THRESHOLD="${THRESHOLD:-0.9}"
PYTHON="${PYTHON:-python}"
NUM_WORKERS="${NUM_WORKERS:-${SLURM_CPUS_ON_NODE:-$(nproc)}}"
TOKENIZER_CLASS=scripts.data.kimi_tokenizer:KimiTokenizer

repo_dir="${SLURM_SUBMIT_DIR:-$PWD}"
task="${SLURM_ARRAY_TASK_ID:?run as a Slurm array task}"
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
# One tokenizer process per CPU.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

log() { echo "[$(date -Is)] task $task: $*"; }

group_json="$(sed -n "$((task + 1))p" "$PLAN")"
if [[ -z "$group_json" ]]; then
    echo "No line $((task + 1)) in $PLAN" >&2
    exit 1
fi
name="$("$PYTHON" -c 'import json, sys; print(json.loads(sys.argv[1])["name"])' "$group_json")"
dest="${OUTPUT_PREFIX%/}"
meta="${METADATA_PREFIX%/}/$name"
if s5cmd ls "$meta/_SUCCESS" >/dev/null 2>&1; then
    # Group names are reused after a re-plan, so skip only if the finished group was
    # built from exactly this plan line; otherwise its shards would silently be lost.
    if s5cmd cat "$meta/manifest.json" | "$PYTHON" -c 'import json, sys
sys.exit(json.load(sys.stdin)["group"] != json.loads(sys.argv[1]))' "$group_json"; then
        log "$meta/_SUCCESS exists, skipping"
        exit 0
    fi
    echo "$meta was built from a different plan line than line $((task + 1)) of" \
        "$PLAN; delete it and $dest/$name.{bin,idx}, or use new prefixes" >&2
    exit 1
fi

work="${SCRATCH_DIR:-/tmp}/decon-tokenize/${SLURM_ARRAY_JOB_ID:-$$}_$task"
rm -rf "$work"
mkdir -p "$work/data" "$work/meta"
# Node-local disk can outlive the job (e.g. a SUNK pod's root overlay), so
# always clean up, also when Slurm cancels the task.
trap 'rm -rf "$work"' EXIT
trap 'exit 143' TERM INT
printf '%s\n' "$group_json" > "$work/group.json"
log "group $name -> $dest/$name.{bin,idx}, metadata $meta, work dir $work"

log "downloading inputs"
"$PYTHON" - "$work/group.json" "$work/input" > "$work/download.txt" <<'PY'
import json, shlex, sys
group = json.load(open(sys.argv[1]))
for key in group["keys"]:
    src, dst = group["prefix"] + key, f"{sys.argv[2]}/{key}"
    print(f"cp {shlex.quote(src)} {shlex.quote(dst)}")
PY
s5cmd run "$work/download.txt" >/dev/null
refs="$REFERENCES"
if [[ "$REFERENCES" == s3://* ]]; then
    refs="$work/refs"
    s5cmd cp "${REFERENCES%/}/*" "$refs/" >/dev/null
fi

if [[ -n "${TOKENIZER_DIR:-}" ]]; then
    tokenizer_dir="$TOKENIZER_DIR"
    tokenizer_source="$TOKENIZER_DIR"
else
    log "downloading $TOKENIZER_REPO@$TOKENIZER_REVISION"
    # Returns <cache>/models--*/snapshots/<commit>.
    tokenizer_dir="$("$PYTHON" -c 'import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], revision=sys.argv[2], cache_dir=sys.argv[3]))' \
        "$TOKENIZER_REPO" "$TOKENIZER_REVISION" "$work/hf")"
    tokenizer_source="$TOKENIZER_REPO@$(basename "$tokenizer_dir")"
fi
# Keep transformers' copies of the tokenizer's remote code per task, not in a
# shared home directory that every task and process writes to.
export HF_MODULES_CACHE="$work/hf_modules"

log "decon detect --purify"
"$DECON_BIN" detect \
    --training-dir "$work/input" \
    --evals-dir "$refs/references" \
    --content-key text \
    --contamination-score-threshold "$THRESHOLD" \
    --purify \
    --cleaned-output-dir "$work/cleaned" \
    --report-output-dir "$work/meta/reports" \
    --worker-threads "$NUM_WORKERS"
rm -rf "$work/input"

log "tokenizing"
"$PYTHON" "$repo_dir/scripts/data/megatron_preprocess.py" \
    --input "$work/cleaned" \
    --output-prefix "$work/shards" \
    --tokenizer "$tokenizer_dir" \
    --tokenizer-class "$TOKENIZER_CLASS" \
    --json-keys text \
    --append-eod \
    --max-local-processes "$NUM_WORKERS"
rm -rf "$work/cleaned"

log "merging"
mapfile -t shards < <(find "$work/shards" -name '*_text.idx' | LC_ALL=C sort | sed 's/\.idx$//')
"$PYTHON" "$repo_dir/scripts/data/megatron_merge.py" \
    --input-prefixes "${shards[@]}" --output-prefix "$work/data/$name"
rm -rf "$work/shards"

log "writing manifest"
"$PYTHON" "$repo_dir/scripts/data/decon_tokenize/write_manifest.py" \
    --group "$work/group.json" \
    --dataset-prefix "$work/data/$name" \
    --reports-dir "$work/meta/reports" \
    --references "$REFERENCES" \
    --references-config "$refs/config.json" \
    --threshold "$THRESHOLD" \
    --decon-version "$("$DECON_BIN" --version)" \
    --tokenizer-dir "$tokenizer_dir" \
    --tokenizer-source "$tokenizer_source" \
    --tokenizer-class "$TOKENIZER_CLASS" \
    --output "$work/meta/manifest.json"

log "uploading"
s5cmd cp "$work/data/*" "$dest/" >/dev/null
s5cmd cp "$work/meta/*" "$meta/" >/dev/null
touch "$work/_SUCCESS"
s5cmd cp "$work/_SUCCESS" "$meta/_SUCCESS" >/dev/null
log "done: $(grep -o '"num_tokens": [0-9]*' "$work/meta/manifest.json")"
