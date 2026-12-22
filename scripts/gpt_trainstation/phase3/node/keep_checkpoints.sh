#!/bin/bash
# Copy chosen checkpoints out of a run's rotating checkpoint folder (keep-latest-k deletes them later).
#   keep_checkpoints.sh <dump folder> <step> [<step> ...]      e.g. ... runs/<run>/dump 1750 3500 5250
# Polls every 2 minutes; a step is copied once its .metadata exists (DCP writes it last) and the folder has
# stopped growing, into <dump folder>/keep/step-N. Exits when every step is copied.
DUMP=$1; shift
mkdir -p "$DUMP/keep"
while :; do
  left=0
  for s in "$@"; do
    src=$DUMP/checkpoint/step-$s dst=$DUMP/keep/step-$s
    [ -e "$dst/.done" ] && continue
    left=1
    [ -e "$src/.metadata" ] || continue
    a=$(du -sb "$src" | cut -f1); sleep 60; b=$(du -sb "$src" | cut -f1)
    [ "$a" = "$b" ] || continue
    rm -rf "$dst"; cp -r "$src" "$dst" && touch "$dst/.done" && echo "$(date -u +%FT%TZ) kept step $s"
  done
  [ $left = 0 ] && exit 0
  sleep 120
done
