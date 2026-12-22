#!/bin/bash
# 12/22: tokenize the new and re-cleaned agentic trace sets (all rollouts kept), same settings as agentic-all.sh.
. /mnt/shared/charlie/phase3/env.sh
R=$P3/raw/hf1222
TOOLS=/mnt/shared/yichuan/assets/mini_swe_agent_2.4.6_tools.json
T=$P3/tok
tok() {
    local name=$1; shift
    echo "== $name"
    nice -n 10 $PY $TT/scripts/gpt_trainstation/phase3/tokenize_traces.py --outcomes all --tokenizer $TOKENIZER --tools $TOOLS \
        --out $T/c1222-$name --num-workers 40 "$@" 2>&1 | grep -v "Warning\|Calling super"
}
tok openswe-goldeval $R/qwen4-35b-a3b-miniswe-traces-openswe-goldeval/traces/*.jsonl.gz
tok swe-rebench-v2-extra-py $R/qwen4-35b-a3b-miniswe-traces-swe-rebench-v2-extra-py/traces/*.jsonl.gz
tok mimo-code $R/qwen4-35b-a3b-miniswe-traces-mimo-code/traces/*.jsonl.gz
tok tmax-cleaned $R/tmax-v1.1-qwen4-35b-a3b-msa-traces-cleaned/data/*.parquet
tok calibforge-cleaned $R/calibforge-qwen4-35b-a3b-msa-traces-cleaned/data/*.parquet
tok facet-cleaned $R/facet-terminal-qwen4-35b-a3b-msa-traces-cleaned/data/*.parquet
tok termigen-cleaned $R/termigen-qwen4-35b-a3b-msa-traces-cleaned/data/*.parquet
echo TOK1222 DONE
