#!/bin/bash
# The Phase 3 launch mix from scratch: download (skipped with SKIP_DOWNLOAD=1, or per set when its REVISION file
# matches), tokenize, then the mix. Logs in $P3/logs/data_prep_1223-<step>.log.
#   bash build_all.sh
. "$(dirname "$0")/common.sh"
run() { echo "$(date -u +%FT%TZ) $1"; bash "$HERE/$1.sh" > "$P3/logs/data_prep_1223-$1.log" 2>&1; }
[ "${SKIP_DOWNLOAD:-0}" = 1 ] || run download
run tokenize
run mix
tail -3 "$P3/logs/data_prep_1223-mix.log"
