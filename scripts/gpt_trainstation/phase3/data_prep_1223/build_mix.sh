#!/bin/bash
# Build the Phase 3 launch mix from the sets of sets.tsv, in three steps: download each set's files from Hugging
# Face at its pinned revision, tokenize each set with scripts/data/prepare_qwen4_sft.py, and link the tokenized
# sets into $TOK/mix-p3-1223c.
#   bash build_mix.sh                    all three steps
#   bash build_mix.sh tokenize mix       only the named steps
# The download needs HF_TOKEN in the environment (the two traces datasets are private).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TT=${TT:-$(cd "$HERE/../../../.." && pwd)}       # repository root
P3=${P3:-/mnt/shared/charlie/phase3}
RAW=${RAW:-$P3/raw-1223c}                        # downloads, one folder per repository of sets.tsv
TOK=${TOK:-$P3/tok-1223c}                        # tokenized sets and the mix
PY=${PY:-python}
TOKENIZER=${TOKENIZER:-$P3/tokenizer/kimi-k3-d1-qwen4}
WORKERS=${WORKERS:-64}

# The rows of sets.tsv, tab separated: name kind copies repo revision files max_tokens options
sets() { grep -v '^#' "$HERE/sets.tsv"; }

# Each set's files into $RAW/<repository name>. A set whose REVISION.<name> file there starts with the pinned
# revision is skipped.
download() {
    sets | while IFS=$'\t' read -r name kind copies repo revision files max_tokens; do
        dir=$RAW/${repo##*/}
        if [[ -f $dir/REVISION.$name && $(cat "$dir/REVISION.$name") == "$revision"* ]]; then
            echo "$name: have $revision"
            continue
        fi
        echo "$name: $repo@$revision -> $dir"
        "$PY" - "$repo" "$revision" "$dir" "$files" "$name" <<'PY'
import fnmatch, glob, os, sys
from huggingface_hub import HfApi, snapshot_download
repo, revision, local_dir, files, name = sys.argv[1:]
sha = HfApi().dataset_info(repo, revision=revision).sha
snapshot_download(repo, repo_type="dataset", revision=sha, local_dir=local_dir,
                  allow_patterns=[files, "README.md"], max_workers=16)
# A file left from an earlier revision that this one no longer has would be tokenized too.
wanted = fnmatch.filter(HfApi().list_repo_files(repo, repo_type="dataset", revision=sha), files)
for path in glob.glob(f"{local_dir}/{files}"):
    if os.path.relpath(path, local_dir) not in wanted:
        os.remove(path)
open(f"{local_dir}/REVISION.{name}", "w").write(sha + "\n")
PY
    done
}

# Each set into $TOK/<name>: the Qwen4 chat rendering on the kimi-k3-d1-qwen4 tokenizer. The eval split is by
# prompt: 0.2% of a single-turn set, 1% of an agentic set. max_tokens comes from sets.tsv.
tokenize() {
    sets | while IFS=$'\t' read -r name kind copies repo revision files max_tokens; do
        fraction=0.002
        if [ "$kind" = agentic ]; then fraction=0.01; fi
        echo "== $name"
        # shellcheck disable=SC2086
        (cd "$TT" && "$PY" scripts/data/prepare_qwen4_sft.py --tokenizer "$TOKENIZER" --out "$TOK/$name" \
            --max-tokens "$max_tokens" --eval-fraction "$fraction" --num-workers "$WORKERS" \
            $RAW/${repo##*/}/$files) < /dev/null
    done
}

# Links of every set into $TOK/mix-p3-1223c, copies per pass from sets.tsv (make_mix.py empties the folder first and
# prints tokens and steps per pass).
mix() {
    specs=()
    while IFS=$'\t' read -r name kind copies repo revision files max_tokens; do
        specs+=("$name=$TOK/$name:$copies")
    done < <(sets)
    "$PY" "$TT/scripts/gpt_trainstation/phase3/make_mix.py" --out "$TOK/mix-p3-1223c" "${specs[@]}"
}

for step in ${*:-download tokenize mix}; do
    case $step in
        download | tokenize | mix) "$step" ;;
        *) echo "unknown step: $step (download, tokenize or mix)" >&2; exit 1 ;;
    esac
done
