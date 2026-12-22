#!/bin/bash
. /mnt/shared/charlie/phase3/env.sh
TOOLS=/mnt/shared/yichuan/assets/mini_swe_agent_2.4.6_tools.json
cd $TT
for part in resolved unresolved; do
    echo "== rts $part"
    $PY $TT/scripts/gpt_trainstation/phase3/tokenize_traces.py --outcomes all --tokenizer $TOKENIZER --tools $TOOLS \
        --out $P3/tok/all-rts-otr-$part --num-workers 16 $P3/raw/rts-otr/data/rts-$part-*.parquet 2>&1 | grep -v "Warning\|Calling super"
done
echo RTS TOK DONE
