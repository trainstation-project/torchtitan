#!/bin/bash
# 12/22 (Charlie: "include both resolved and likely good by rules"): RTS unresolved rollouts in the "keep" bucket
# of $P3/rts-filter/tags-rts.parquet (bucket.py: own checks pass at the end, or the task solved by another rollout;
# no infra / degenerate rule fired first) -> raw/rts-otr-good, tokenized with and without the verifier-access
# filter, then mix-p3-1222-clean-rts-good (clean SWE sets, terminal sets, RTS resolved + good, all filtered)
# and mix-p3-1222-rts-good (the same without the filter).
. /mnt/shared/charlie/phase3/env.sh
TOOLS=/mnt/shared/yichuan/assets/mini_swe_agent_2.4.6_tools.json
T=$P3/tok
mkdir -p $P3/raw/rts-otr-good/data
$PY - <<'PY'
import pandas as pd, pyarrow.parquet as pq
P3 = "/mnt/shared/charlie/phase3"
t = pd.read_parquet(f"{P3}/rts-filter/tags-rts.parquet", columns=["src_file", "row_idx", "bucket", "reason"])
k = t[(t.bucket == "keep")]
print("keep rollouts", len(k), k.reason.value_counts().to_dict())
n = 0
for f, g in k.groupby("src_file"):
    tab = pq.read_table(f"{P3}/raw/rts-otr/data/{f}")
    sub = tab.take(sorted(g.row_idx.tolist()))
    pq.write_table(sub, f"{P3}/raw/rts-otr-good/data/good-{f}")
    n += sub.num_rows
print("written rows", n)
PY
for flt in clean all; do
    ARGS=(); [ $flt = clean ] && ARGS=(--drop-verifier-access)
    echo "== rts-otr-good ($flt)"
    nice -n 10 $PY $TT/scripts/gpt_trainstation/phase3/tokenize_traces.py --outcomes all "${ARGS[@]}" \
        --tokenizer $TOKENIZER --tools $TOOLS --out $T/$flt-rts-otr-good --num-workers ${NW:-24} \
        $P3/raw/rts-otr-good/data/*.parquet 2>&1 | grep -v "Warning\|Calling super"
done
cd $T
S="math_k4=math_k4 nemotron_math_v4=nemotron_math_v4 omr=omr code_pool4=code_pool4 ocr2=ocr2 rstar_seed=rstar_seed if_sft_v2=if_sft_v2"
TERM="term-tmax=c1222-tmax-cleaned:2 term-calibforge=c1222-calibforge-cleaned:2 term-facet=c1222-facet-cleaned:2
      term-termigen=c1222-termigen-cleaned:2"
CLEAN="swe-scale-swe=clean-scale-swe:2 swe-rebench-v2.1=clean-swe-rebench-v2.1:2 swe-openswe=clean-openswe:2
       swe-openswe-goldeval=clean-openswe-goldeval:2 swe-v2-extra-py=clean-swe-rebench-v2-extra-py:2
       swe-mimo-code=clean-mimo-code:2"
ALL="swe-scale-swe=all-scale-swe:2 swe-rebench-v2.1=all-swe-rebench-v2.1:2 swe-openswe=all-openswe:2
     swe-openswe-goldeval=c1222-openswe-goldeval:2 swe-v2-extra-py=c1222-swe-rebench-v2-extra-py:2
     swe-mimo-code=c1222-mimo-code:2"
M=$TT/scripts/gpt_trainstation/phase3/make_mix.py
$PY $M --out mix-p3-1222-clean-rts-good $S $CLEAN $TERM rts-resolved=clean-rts-otr-resolved:2 rts-good=clean-rts-otr-good:2
$PY $M --out mix-p3-1222-rts-good $S $ALL $TERM rts-resolved=all-rts-otr-resolved:2 rts-good=all-rts-otr-good:2
echo RTSGOOD DONE
