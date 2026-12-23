#!/bin/bash
# The seven single-turn sets: filters of the mid-train data plan (convert_single_turn.py), then the Qwen4 chat
# rendering on the kimi-k3-d1-qwen4 tokenizer (scripts/data/prepare_qwen4_sft.py) into $TOK/<name>.
#   bash single_turn.sh [name ...]       (default: every single-turn row of sets.tsv)
# nemotron_math_v4, omr and ocr2 keep rows up to 32,768 tokens ("up to 32k tok" in the plan), the others up to the
# 131,072 training context. if_sft_v2 ends with the loss on the last assistant turn of each row (last_turn_loss.py).
. "$(dirname "$0")/common.sh"
names=${*:-$(sets single | cut -f1)}
GRANITE_TOKENIZER=${GRANITE_TOKENIZER:-/mnt/shared/charlie/sft-repro/work/models/granite-4.1-3b-base-chatml/tokenizer.json}

convert() {  # <name> <raw folder> [options]
    local name=$1 raw=$2; shift 2
    "$PY" "$TOOLS_DIR/convert_single_turn.py" "$name" --raw "$raw" --out "$CONV/$name" --workers "$WORKERS" "$@"
}
tokenize() {  # <name> <max tokens> <out> <inputs...>
    local name=$1 max=$2 out=$3; shift 3
    (cd "$TT" && "$PY" scripts/data/prepare_qwen4_sft.py --tokenizer "$TOKENIZER" --out "$out" --max-tokens "$max" \
        --eval-fraction 0.002 --num-workers "$WORKERS" "$@")
}

for name in $names; do
    echo "== $name"
    case $name in
        math_k4 | code_pool4)  # used as is
            # shellcheck disable=SC2046
            tokenize "$name" 131072 "$TOK/$name" $(find "$RAW/$name" -name "train-*.parquet" | sort) ;;
        nemotron_math_v4)
            convert "$name" "$RAW/$name"
            # shellcheck disable=SC2046
            tokenize "$name" 32768 "$TOK/$name" $(find "$CONV/$name" -name "*.parquet" | sort) ;;
        omr)  # problems that Nemotron-SFT-Math-v4 already has are dropped
            "$PY" "$TOOLS_DIR/convert_single_turn.py" keys --raw "$RAW/nemotron_math_v4" --out "$CONV/keys/nemotron_math_v4"
            convert omr "$RAW/omr" --tokenizer "$TOKENIZER" --min-tokens 5000 --max-tokens 32000 --max-solve-rate 0.3 \
                --per-problem 4 --exclude "$CONV/keys/nemotron_math_v4"
            # shellcheck disable=SC2046
            tokenize "$name" 32768 "$TOK/$name" $(find "$CONV/$name" -name "*.parquet" | sort) ;;
        ocr2)
            "$PY" "$TOOLS_DIR/ocr2_questions.py" --ocr2 "$RAW/ocr2" --sources "$RAW/ocr2_sources" \
                --out "$CONV/ocr2_questions.parquet"
            convert ocr2 "$RAW/ocr2" --questions "$CONV/ocr2_questions.parquet"
            # shellcheck disable=SC2046
            tokenize "$name" 32768 "$TOK/$name" $(find "$CONV/$name" -name "*.parquet" | sort) ;;
        rstar_seed)  # rStar seed traces that code_pool4 already has are dropped; other traces of their problems stay
            "$PY" "$TOOLS_DIR/convert_single_turn.py" keys --raw "$RAW/code_pool4" --out "$CONV/keys/code_pool4"
            convert rstar_seed "$RAW/rstar_seed" --exclude-traces "$CONV/keys/code_pool4"
            # shellcheck disable=SC2046
            tokenize "$name" 131072 "$TOK/$name" $(find "$CONV/$name" -name "*.parquet" | sort) ;;
        if_sft_v2)  # chat rows decoded from the Granite-pretokenized copy, then the loss on the last turn only
            "$PY" "$HERE/if_sft_v2_from_granite.py" "$RAW/if_sft_v2/pretokenized/data.parquet" "$GRANITE_TOKENIZER" \
                "$CONV/if_sft_v2"
            # shellcheck disable=SC2046
            tokenize "$name" 131072 "$TOK/if_sft_v2-allturns" $(find "$CONV/$name" -name "*.parquet" | sort)
            "$PY" "$TOOLS_DIR/last_turn_loss.py" "$TOK/if_sft_v2-allturns" "$TOK/if_sft_v2" --tokenizer "$TOKENIZER" ;;
        *) echo "unknown single-turn set $name" >&2; exit 1 ;;
    esac
done
