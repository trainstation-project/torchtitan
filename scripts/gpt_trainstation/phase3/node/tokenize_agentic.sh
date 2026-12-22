#!/bin/bash
# Tokenize all six agentic trace sets with every rollout kept (solved or not), then build the mix:
# single-turn sets once and agentic sets twice per pass, so 2 passes = 2 and 4 epochs.
. /mnt/shared/charlie/phase3/env.sh
W=/mnt/shared/wxzheng/tracegen/hf_org
TOOLS=/mnt/shared/yichuan/assets/mini_swe_agent_2.4.6_tools.json
T=$P3/tok
tok() {  # <name> <files...>
    local name=$1; shift
    echo "== $name"
    $PY $TT/scripts/gpt_trainstation/phase3/tokenize_traces.py --outcomes all --tokenizer $TOKENIZER --tools $TOOLS \
        --out $T/all-$name --num-workers 96 "$@" 2>&1 | grep -v "Warning\|Calling super"
}
tok scale-swe $W/scale-swe/repo/traces/*.jsonl.gz
tok swe-rebench-v2.1 $W/swe-rebench-v2.1/repo/traces/*.jsonl.gz
tok openswe $W/openswe/repo/traces/*.jsonl.gz
tok tmax $P3/raw/tmax-msa/data/*.parquet
tok calibforge $P3/raw/calibforge-msa/data/*.parquet
tok facet-terminal $P3/raw/facet-terminal-msa/data/*.parquet
$PY $TT/scripts/gpt_trainstation/phase3/make_mix.py --out $T/mix-p3-2x4-all \
    math_k4=$T/math_k4 nemotron_math_v4=$T/nemotron_math_v4 omr=$T/omr \
    code_pool4=$T/code_pool4 ocr2=$T/ocr2 rstar_seed=$T/rstar_seed if_sft_v2=$T/if_sft_v2 \
    swe-scale-swe=$T/all-scale-swe:2 swe-rebench-v2.1=$T/all-swe-rebench-v2.1:2 swe-openswe=$T/all-openswe:2 \
    term-tmax=$T/all-tmax:2 term-calibforge=$T/all-calibforge:2 term-facet=$T/all-facet-terminal:2 2>&1 | grep -v Warning
echo AGENTIC ALL DONE
