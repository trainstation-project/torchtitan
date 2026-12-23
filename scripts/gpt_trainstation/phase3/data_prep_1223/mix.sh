#!/bin/bash
# Link the tokenized sets into the launch mix folder $TOK/mix-p3-1223 (make_mix.py: copies per pass from sets.tsv;
# it empties the folder first) and print tokens and steps per pass. UPSTREAM_FETCH=keep builds
# $TOK/mix-p3-1223-keepupstream from the -keepupstream SWE sets instead.
. "$(dirname "$0")/common.sh"
UPSTREAM_FETCH=${UPSTREAM_FETCH:-drop}
out=$TOK/mix-p3-1223 specs=()
[ "$UPSTREAM_FETCH" = keep ] && out=$TOK/mix-p3-1223-keepupstream
while IFS=$'\t' read -r name kind copies repo revision raw files filters; do
    dir=$TOK/$name
    [[ $UPSTREAM_FETCH == keep && $filters == *tags=* ]] && dir=$TOK/$name-keepupstream
    specs+=("$name=$dir:$copies")
done < <(sets single; sets agentic)
"$PY" "$TOOLS_DIR/make_mix.py" --out "$out" "${specs[@]}"
