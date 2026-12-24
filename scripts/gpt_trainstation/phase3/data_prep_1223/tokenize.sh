#!/bin/bash
# Tokenize the sets of sets.tsv with scripts/data/prepare_qwen4_sft.py (the Qwen4 chat rendering on the
# kimi-k3-d1-qwen4 tokenizer) into $TOK/<name>.
#   bash tokenize.sh [name ...]          (default: every set)
# The eval split is by prompt: 0.2% of a single-turn set, 1% of an agentic set. max_tokens and the other options
# of a set come from sets.tsv.
. "$(dirname "$0")/common.sh"
while IFS=$'\t' read -r name kind copies repo revision files max_tokens options; do
    [ $# -gt 0 ] && [[ " $* " != *" $name "* ]] && continue
    fraction=0.002
    [ "$kind" = agentic ] && fraction=0.01
    [ "$options" = - ] && options=
    echo "== $name"
    # shellcheck disable=SC2086
    (cd "$TT" && "$PY" scripts/data/prepare_qwen4_sft.py --tokenizer "$TOKENIZER" --out "$TOK/$name" \
        --max-tokens "$max_tokens" --eval-fraction "$fraction" --num-workers "$WORKERS" $options \
        $RAW/${repo##*/}/$files) < /dev/null 2>&1 | grep -v "Warning\|Calling super"
done < <(sets single; sets agentic)
