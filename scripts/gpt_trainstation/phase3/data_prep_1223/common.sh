# Settings shared by the data_prep_1223 scripts (sourced). Every output folder is new: nothing under the 12/22 tok/
# folders is read or written.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TT=${TT:-$(cd "$HERE/../../../.." && pwd)}       # repository root
P3=${P3:-/mnt/shared/charlie/phase3}
RAW=${RAW:-$P3/raw-1223}                         # downloads, one folder per row of sets.tsv
CONV=${CONV:-$P3/conv-1223}                      # single-turn chat rows after the filters
TOK=${TOK:-$P3/tok-1223}                         # tokenized sets and the mix
PY=${PY:-python}
TOKENIZER=${TOKENIZER:-$P3/tokenizer/kimi-k3-d1-qwen4}
TOOLS=${TOOLS:-/mnt/shared/yichuan/assets/mini_swe_agent_2.4.6_tools.json}  # mini-swe-agent 2.4.6 bash tool
WORKERS=${WORKERS:-64}
TOOLS_DIR=$TT/scripts/gpt_trainstation/phase3
mkdir -p "$TOK" "$CONV" "$P3/logs"

# sets <kind>: the rows of sets.tsv of that kind ("all" for every row), tab separated.
sets() { awk -F'\t' -v k="$1" '!/^#/ && NF && (k == "all" || $2 == k)' "$HERE/sets.tsv"; }
