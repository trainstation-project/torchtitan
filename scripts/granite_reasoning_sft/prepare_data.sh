#!/usr/bin/env bash
# Build the two training sets from their public sources. DATA.md explains every step and gives the
# row counts to expect. CPU only; the code part runs programs in the eval sandbox, so do not run it
# next to a LiveCodeBench eval on the same machine.
#
#   ./setup.sh                 # once
#   ./prepare_data.sh math     -> $SFT_WORK/data_math_speciale_k4_v1     143,761 rows / 1.681B tokens
#   ./prepare_data.sh code     -> $SFT_WORK/data_code_pool4_aligned_v2   212,118 rows / 1.645B tokens
#
# Disk: about 280 GB of downloads for math, 120 GB for code (under $HF_HOME).
set -euo pipefail
. "$(dirname "$0")/env.sh"
S=$SFT_CODE; P=$SFT_PYTHON
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= PYTHONPATH=$REPO
cd "$SFT_WORK"

case ${1:?usage: prepare_data.sh math|code} in
math)
  # 1. Download (no token needed): the whole no-tool files, as 1 GB ranges.
  $P "$S/download_more.py" math_v3_full          # nvidia/Nemotron-SFT-Math-v3          data/train.jsonl
  $P "$S/download_more.py" cascade2_math_full    # nvidia/Nemotron-Cascade-2-SFT-Data   math/math_notool.jsonl
  # 2. Per source: select -> align -> clean (MATH-STD) -> leak gate -> all-row check against the eval.
  MAX_PER_PROBLEM=8 "$S/build_math.sh" math_v3_k8 c2_full_k8
  ALIGN_MODE=nonint MAX_PER_PROBLEM=8 "$S/build_math.sh" math_v3_k8_nonint
  # 3. Pool by problem: majority answer, drop identical traces, keep the 4 shortest, shuffle.
  MIX_MAX_PER_PROBLEM=4 MIX_ANSWER_MAJORITY=1 $P "$S/mix_data.py" data_math_speciale_k4_v1 \
    data_math_math_v3_k8_aligned_v2 data_math_math_v3_k8_nonint_aligned_v2 data_math_c2_full_k8_aligned_v2
  # 4. Audits against AIME 2025 / 2026.
  $P "$S/analysis/leak_audit.py" math analysis_leak_math.json data_math_speciale_k4_v1
  $P "$S/analysis/leak_closest_question.py" data_math_speciale_k4_v1
  $P "$S/analysis/leak_fulltext_scan.py" data_math_speciale_k4_v1
  ;;
code)
  # 1. Download.
  $P "$S/download_more.py" rstar_seed            # microsoft/rStar-Coder                      seed_sft/ (20 shards)
  $P "$S/download_more.py" rstar_syn             # microsoft/rStar-Coder                      synthetic_sft/ (15 shards)
  $P "$S/download_more.py" pt_code               # nvidia/Nemotron-Post-Training-Dataset-v1   data/code-* (24 shards)
  $P "$S/download_more.py" am_code               # a-m-team/AM-Thinking-v1-Distilled          code.jsonl
  $P "$S/download_more.py" taco code_contests lcb nemo_cp   # test sets; Nemotron-SFT-Competitive-Programming-v2 python_00
  # 2. Per source: collect (CODE-STD) -> run every program in the eval sandbox -> finalize -> leak gate.
  "$S/build_code.sh" rstar_seed rstar_syn am_code pt_code
  $P "$S/mix_data.py" data_code_rstar_aligned_v2 data_code_rstar_seed_aligned_v2 data_code_rstar_syn_aligned_v2
  #    Post-Training-v1 again with 4 verified traces per problem (reuses the verified candidates).
  ln -sfn code_pt_code data_raw/code_pt_code_k4
  MAX_PER_PROBLEM=4 $P "$S/prepare_more_code.py" finalize pt_code_k4
  $P -I "$S/analysis/leak_scan.py" --drop "$SFT_WORK/ext/process_entry" data_code_pt_code_k4_aligned_v2
  # 3. Nemotron-SFT-Competitive-Programming-v2 (2% of the final set; an older chain, see DATA.md).
  mkdir -p analysis
  $P "$S/analysis/code_features.py"
  (cd "$SFT_EVAL_DIR" && "$SFT_EVAL_PYTHON" "$S/analysis/verify_code.py" && "$SFT_EVAL_PYTHON" "$S/analysis/verify_code.py" cc)
  (cd "$SFT_EVAL_DIR" && "$SFT_EVAL_PYTHON" "$S/analysis/verify_code_fn.py")
  $P "$S/select_code_lcb.py" 10               # up to 10 passing solutions per problem
  $P "$S/align_code_stdin.py"
  $P "$S/clean_code.py" data_code_lcb_stdin32k data_code_lcb_stdin32k_v2
  $P "$S/clean_echo_code.py" data_code_lcb_stdin32k_v2 data_code_nemocp_clean_v2
  # 4. Pool by problem: drop problems held out in any input, keep the 4 shortest traces, shuffle.
  MIX_MAX_PER_PROBLEM=4 $P "$S/mix_data.py" data_code_pool4_aligned_v2 \
    data_code_am_code_aligned_v2 data_code_pt_code_k4_aligned_v2 data_code_nemocp_clean_v2 data_code_rstar_aligned_v2
  # 5. Audit against LiveCodeBench v6.
  $P "$S/analysis/leak_audit.py" code analysis_leak_code.json data_code_pool4_aligned_v2
  ;;
*) echo "usage: prepare_data.sh math|code"; exit 1 ;;
esac
