#!/bin/bash
# The fourteen agentic sets: tokenize_traces.py on the raw rollouts of each agentic row of sets.tsv, into $TOK/<name>.
#   bash agentic.sh [name ...]           (default: every agentic row)
# Every set: all outcomes kept (solved or not), rows up to 131,072 tokens, --min-assistant-turns 2, --drop-identity,
# --mask-rejected-turns, effort high, 1% eval split by task prompt. "verifier" rows add --drop-verifier-access;
# "tags=<source>" rows add the swe_tag_drops.py list of that source. UPSTREAM_FETCH=keep (default drop) keeps the
# rollouts with William's upstream_fetch tag and writes those sets to $TOK/<name>-keepupstream instead.
. "$(dirname "$0")/common.sh"
UPSTREAM_FETCH=${UPSTREAM_FETCH:-drop}
DROPS=$TOK/swe-tag-drops
if [ ! -d "$DROPS" ]; then
    "$PY" "$HERE/swe_tag_drops.py" "$RAW/qwen4-35b-a3b-miniswe-traces-tags/index.parquet" "$DROPS"
fi
sets agentic | while IFS=$'\t' read -r name kind copies repo revision raw files filters; do
    [ $# -gt 0 ] && [[ " $* " != *" $name "* ]] && continue
    args=() out=$TOK/$name
    [[ ,$filters, == *,verifier,* ]] && args+=(--drop-verifier-access)
    if [[ $filters =~ tags=([^,]+) ]]; then
        source=${BASH_REMATCH[1]}
        if [ "$UPSTREAM_FETCH" = keep ]; then
            args+=(--drop-ids "$DROPS/$source.txt"); out=$TOK/$name-keepupstream
        else
            args+=(--drop-ids "$DROPS/$source-upstream.txt")
        fi
    elif [ "$UPSTREAM_FETCH" = keep ]; then
        continue  # only the tagged SWE sets differ
    fi
    echo "== $name -> $out"
    # shellcheck disable=SC2086
    "$PY" "$TOOLS_DIR/tokenize_traces.py" --outcomes all --min-assistant-turns 2 --drop-identity --mask-rejected-turns \
        "${args[@]}" --tokenizer "$TOKENIZER" --tools "$TOOLS" --out "$out" --num-workers "$WORKERS" \
        $RAW/$raw/$files < /dev/null 2>&1 | grep -v "Warning\|Calling super"
done
