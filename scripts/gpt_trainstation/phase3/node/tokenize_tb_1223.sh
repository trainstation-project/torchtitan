#!/bin/bash
# 12/23: the two new TB2.1 terminal sets (terminaltraj, terminal-lego), downloaded into raw/hf1223 at the revisions
# in each REVISION file. Same tokenizer, tools and settings as the four terminal sets in tokenize_agentic_1222.sh
# (all rollouts kept); the --drop-verifier-access twin (-noverif) is written too, for comparison. Run it with TT set to
# a checkout of this branch (tokenize_traces.py needs --drop-verifier-access); ONLY=noverif runs the twins alone.
. /mnt/shared/charlie/phase3/env.sh
R=$P3/raw/hf1223
TOOLS=/mnt/shared/yichuan/assets/mini_swe_agent_2.4.6_tools.json
T=$P3/tok
tok() {
    local out=$1; shift
    echo "== $out"
    nice -n 10 $PY $TT/scripts/gpt_trainstation/phase3/tokenize_traces.py --outcomes all --tokenizer $TOKENIZER --tools $TOOLS \
        --out $T/$out --num-workers ${NW:-24} "$@" 2>&1 | grep -v "Warning\|Calling super"
}
for s in terminaltraj terminal-lego; do
    [ "$ONLY" = noverif ] || tok c1223-$s $R/$s-qwen4-35b-a3b-msa-traces-cleaned/data/*.parquet
    tok c1223-$s-noverif --drop-verifier-access $R/$s-qwen4-35b-a3b-msa-traces-cleaned/data/*.parquet
done
echo TB1223 DONE
