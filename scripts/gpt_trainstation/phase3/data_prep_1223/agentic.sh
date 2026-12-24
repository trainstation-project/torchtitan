#!/bin/bash
# The fourteen agentic sets: tokenize_traces.py on the raw rollouts of each agentic row of sets.tsv, into $TOK/<name>.
#   bash agentic.sh [name ...]           (default: every agentic row)
# Every set: all outcomes kept (solved or not), rows up to 131,072 tokens, --min-assistant-turns 2, --drop-identity,
# effort high, 1% eval split by task prompt. "verifier" rows add --drop-verifier-access; "mask" rows add
# --mask-rejected-turns; "tags=<source>" rows add the swe_tag_drops.py list of that source. By default
# (UPSTREAM_FETCH=keep, Charlie 12/23) the rollouts with William's upstream_fetch tag stay and the tagged sets go to
# $TOK/<name>-keepupstream; UPSTREAM_FETCH=drop also drops them and writes the tagged sets to $TOK/<name>. The other
# sets go to $TOK/<name> in both modes (they do not depend on it).
. "$(dirname "$0")/common.sh"
UPSTREAM_FETCH=${UPSTREAM_FETCH:-keep}
DROPS=$TOK/swe-tag-drops
if [ ! -d "$DROPS" ]; then
    "$PY" "$HERE/swe_tag_drops.py" "$RAW/qwen4-35b-a3b-miniswe-traces-tags/index.parquet" "$DROPS"
fi
sets agentic | while IFS=$'\t' read -r name kind copies repo revision raw files filters; do
    [ $# -gt 0 ] && [[ " $* " != *" $name "* ]] && continue
    args=() out=$TOK/$name
    [[ ,$filters, == *,verifier,* ]] && args+=(--drop-verifier-access)
    [[ ,$filters, == *,mask,* ]] && args+=(--mask-rejected-turns)
    if [[ $filters =~ tags=([^,]+) ]]; then
        source=${BASH_REMATCH[1]}
        if [ "$UPSTREAM_FETCH" = keep ]; then
            args+=(--drop-ids "$DROPS/$source.txt"); out=$TOK/$name-keepupstream
        else
            args+=(--drop-ids "$DROPS/$source-upstream.txt")
        fi
    fi
    echo "== $name -> $out"
    # shellcheck disable=SC2086
    "$PY" "$TOOLS_DIR/tokenize_traces.py" --outcomes all --min-assistant-turns 2 --drop-identity \
        "${args[@]}" --tokenizer "$TOKENIZER" --tools "$TOOLS" --out "$out" --num-workers "$WORKERS" \
        $RAW/$raw/$files < /dev/null 2>&1 | grep -v "Warning\|Calling super"
done
