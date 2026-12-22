#!/bin/bash
# 12/22: the SWE sets and RTS resolved again, without rollouts that read or search for the verifier's files
# (--drop-verifier-access), then mix-p3-1222-clean (SWE cleaned, terminal sets as in mix-p3-1222) and
# mix-p3-1222-clean-rts (plus RTS resolved, cleaned). Same tokenizer, tools and settings as before.
. /mnt/shared/charlie/phase3/env.sh
W=/mnt/shared/wxzheng/tracegen/hf_org
R=$P3/raw/hf1222
TOOLS=/mnt/shared/yichuan/assets/mini_swe_agent_2.4.6_tools.json
T=$P3/tok
tok() {
    local name=$1; shift
    echo "== $name"
    nice -n 10 $PY $TT/scripts/gpt_trainstation/phase3/tokenize_traces.py --outcomes all --drop-verifier-access \
        --tokenizer $TOKENIZER --tools $TOOLS --out $T/clean-$name --num-workers ${NW:-48} "$@" 2>&1 \
        | grep -v "Warning\|Calling super"
}
tok scale-swe $W/scale-swe/repo/traces/*.jsonl.gz
tok swe-rebench-v2.1 $W/swe-rebench-v2.1/repo/traces/*.jsonl.gz
tok openswe $W/openswe/repo/traces/*.jsonl.gz
tok openswe-goldeval $R/qwen4-35b-a3b-miniswe-traces-openswe-goldeval/traces/*.jsonl.gz
tok swe-rebench-v2-extra-py $R/qwen4-35b-a3b-miniswe-traces-swe-rebench-v2-extra-py/traces/*.jsonl.gz
tok mimo-code $R/qwen4-35b-a3b-miniswe-traces-mimo-code/traces/*.jsonl.gz
tok rts-otr-resolved $P3/raw/rts-otr/data/rts-resolved-*.parquet
cd $T
S="math_k4=math_k4 nemotron_math_v4=nemotron_math_v4 omr=omr code_pool4=code_pool4 ocr2=ocr2 rstar_seed=rstar_seed if_sft_v2=if_sft_v2"
A="swe-scale-swe=clean-scale-swe:2 swe-rebench-v2.1=clean-swe-rebench-v2.1:2 swe-openswe=clean-openswe:2
   swe-openswe-goldeval=clean-openswe-goldeval:2 swe-v2-extra-py=clean-swe-rebench-v2-extra-py:2
   swe-mimo-code=clean-mimo-code:2 term-tmax=c1222-tmax-cleaned:2 term-calibforge=c1222-calibforge-cleaned:2
   term-facet=c1222-facet-cleaned:2 term-termigen=c1222-termigen-cleaned:2"
M=$TT/scripts/gpt_trainstation/phase3/make_mix.py
$PY $M --out mix-p3-1222-clean $S $A
$PY $M --out mix-p3-1222-clean-rts $S $A rts-resolved=clean-rts-otr-resolved:2
echo CLEAN1222 DONE
