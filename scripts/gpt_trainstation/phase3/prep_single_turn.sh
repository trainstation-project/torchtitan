#!/bin/bash
# Phase 3.1 data: download the single-turn reasoning datasets, filter them as in the mid-train data plan, and
# tokenize them in Qwen4's chat format on the kimi-k3-d1 tokenizer.
#
#   bash prep_single_turn.sh <stage> [dataset ...]      stages: download, questions, convert, tokenize, mix, all
#
# Everything is kept under $P3 (default /mnt/shared/charlie/phase3):
#   raw/<dataset>         files from Hugging Face
#   conv/<dataset>        chat rows (messages) after the filters
#   tok/<dataset>/{train,eval}/*.parquet   input_ids and loss_mask
#   tok/mix-3p1/{train,eval}               links to all of the above: --dataloader.dataset_path
# Rows of the three sets that the plan limits to 32k tokens are dropped above 32,768 tokens of the rendered chat;
# the sets used as is and rStar-Coder keep every row that fits the 128K training context.
# IF_SFT_V2 is a local copy of trainstation-project/if-sft-v2 (private); the others are public.
set -euo pipefail

P3=${P3:-/mnt/shared/charlie/phase3}
TT=${TT:-$P3/torchtitan}                        # trainstation-project/torchtitan checkout
PY=${PY:-python}
TOKENIZER=${TOKENIZER:-$P3/tokenizer/kimi-k3-d1-qwen4}
IF_SFT_V2=${IF_SFT_V2:-$P3/raw/if_sft_v2}
WORKERS=${WORKERS:-64}
CONTEXT=${CONTEXT:-131072}                      # rows longer than the training context are dropped
HERE=$(cd "$(dirname "$0")" && pwd)
ALL="math_k4 nemotron_math_v4 omr code_pool4 ocr2 rstar_seed if_sft_v2"

stage=$1
shift
datasets=${*:-$ALL}

download() {  # <repo> <local folder> <include pattern ...>
    local repo=$1 dir=$2
    shift 2
    "$PY" - "$repo" "$dir" "$@" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, local_dir, *patterns = sys.argv[1:]
snapshot_download(repo, repo_type="dataset", local_dir=local_dir, allow_patterns=patterns, max_workers=16)
EOF
}

do_download() {
    case $1 in
        math_k4) download shuo-yuan/granite-sft-math-speciale-k4 "$P3/raw/math_k4" "*.parquet" ;;
        code_pool4) download shuo-yuan/granite-sft-code-pool4 "$P3/raw/code_pool4" "*.parquet" ;;
        nemotron_math_v4) download nvidia/Nemotron-SFT-Math-v4 "$P3/raw/nemotron_math_v4" "*.parquet" ;;
        omr) download nvidia/OpenMathReasoning "$P3/raw/omr" "data/cot-*.parquet" ;;
        ocr2)
            download nvidia/OpenCodeReasoning-2 "$P3/raw/ocr2" "train/python/*.parquet"
            download BAAI/TACO "$P3/raw/ocr2_sources/BAAI__TACO" "ALL/*.parquet"
            download codeparrot/apps "$P3/raw/ocr2_sources/codeparrot__apps" "*.jsonl"
            download deepmind/code_contests "$P3/raw/ocr2_sources/deepmind__code_contests" "data/*.parquet"
            download open-r1/codeforces "$P3/raw/ocr2_sources/open-r1__codeforces" "data/*.parquet"
            ;;
        rstar_seed) download microsoft/rStar-Coder "$P3/raw/rstar_seed" "seed_sft/*.parquet" ;;
        if_sft_v2) test -d "$IF_SFT_V2" || echo "if_sft_v2: no local copy at $IF_SFT_V2" ;;
    esac
}

convert() {  # <dataset> <raw folder> [options]
    local name=$1 raw=$2
    shift 2
    "$PY" "$HERE/convert_single_turn.py" "$name" --raw "$raw" --out "$P3/conv/$name" --workers "$WORKERS" "$@" \
        2>&1 | tee "$P3/logs/convert-$name.log"
}

do_convert() {
    mkdir -p "$P3/logs" "$P3/conv"
    case $1 in
        math_k4 | code_pool4 | if_sft_v2) ;;  # used as is
        nemotron_math_v4)
            convert nemotron_math_v4 "$P3/raw/nemotron_math_v4"
            ;;
        omr)
            # Problems that Nemotron-SFT-Math-v4 already has are dropped.
            "$PY" "$HERE/convert_single_turn.py" keys --raw "$P3/raw/nemotron_math_v4" --out "$P3/conv/keys/nemotron_math_v4"
            convert omr "$P3/raw/omr" --tokenizer "$TOKENIZER" --min-tokens 5000 --max-tokens 32000 \
                --max-solve-rate 0.3 --per-problem 4 --exclude "$P3/conv/keys/nemotron_math_v4"
            ;;
        ocr2)
            test -f "$P3/conv/ocr2_questions.parquet" || "$PY" "$HERE/ocr2_questions.py" --ocr2 "$P3/raw/ocr2" \
                --sources "$P3/raw/ocr2_sources" --out "$P3/conv/ocr2_questions.parquet"
            convert ocr2 "$P3/raw/ocr2" --questions "$P3/conv/ocr2_questions.parquet"
            ;;
        rstar_seed)
            "$PY" "$HERE/convert_single_turn.py" keys --raw "$P3/raw/code_pool4" --out "$P3/conv/keys/code_pool4"
            # The rStar seed traces that the code pool already has are dropped; other traces of its problems stay.
            convert rstar_seed "$P3/raw/rstar_seed" --exclude-traces "$P3/conv/keys/code_pool4"
            ;;
    esac
}

do_tokenize() {
    local name=$1 inputs max_tokens=$CONTEXT
    case $name in
        nemotron_math_v4 | omr | ocr2) max_tokens=32768 ;;  # "up to 32k tok" in the plan
    esac
    case $name in
        math_k4 | code_pool4) inputs=$(find "$P3/raw/$name" -name "train-*.parquet" | sort) ;;
        if_sft_v2) inputs=$(find "$IF_SFT_V2" \( -name "*.parquet" -o -name "*.jsonl" -o -name "*.jsonl.gz" \) | grep -vi "heldout\|eval\|test" | sort) ;;
        *) inputs=$(find "$P3/conv/$name" -name "*.parquet" | sort) ;;
    esac
    mkdir -p "$P3/logs"
    # shellcheck disable=SC2086
    (cd "$TT" && "$PY" scripts/data/prepare_qwen4_sft.py --tokenizer "$TOKENIZER" --out "$P3/tok/$name" \
        --max-tokens "$max_tokens" --eval-fraction 0.002 --num-workers "$WORKERS" $inputs) \
        2>&1 | tee "$P3/logs/tokenize-$name.log"
}

do_mix() {
    local mix=$P3/tok/mix-3p1 name f
    mkdir -p "$mix/train" "$mix/eval"
    for name in $datasets; do
        for split in train eval; do
            for f in "$P3/tok/$name/$split"/*.parquet; do
                ln -sfn "$f" "$mix/$split/$name-$(basename "$f")"
            done
        done
    done
    ls "$mix/train" | wc -l
}

for name in $datasets; do
    case $stage in
        download) do_download "$name" ;;
        convert) do_convert "$name" ;;
        tokenize) do_tokenize "$name" ;;
        all)
            do_download "$name"
            do_convert "$name"
            do_tokenize "$name"
            ;;
    esac
done
if [ "$stage" = mix ] || [ "$stage" = all ]; then do_mix; fi
