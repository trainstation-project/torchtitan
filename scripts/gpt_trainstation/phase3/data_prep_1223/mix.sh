#!/bin/bash
# Link the tokenized sets into the launch mix folder $TOK/mix-p3-1223c (make_mix.py: copies per pass from sets.tsv; it
# empties the folder first) and print tokens and steps per pass.
. "$(dirname "$0")/common.sh"
specs=()
while IFS=$'\t' read -r name kind copies repo revision files max_tokens options; do
    specs+=("$name=$TOK/$name:$copies")
done < <(sets single; sets agentic)
"$PY" "$TOOLS_DIR/make_mix.py" --out "$TOK/mix-p3-1223c" "${specs[@]}"
