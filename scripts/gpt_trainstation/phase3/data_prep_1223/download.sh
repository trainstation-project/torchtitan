#!/bin/bash
# Download every row of sets.tsv into $RAW/<raw> at its pinned revision (HF_TOKEN in the environment for the
# private trainstation-project sets). A folder whose REVISION file starts with the pinned revision is skipped.
#   bash download.sh [name ...]
. "$(dirname "$0")/common.sh"
sets all | while IFS=$'\t' read -r name kind copies repo revision raw files filters; do
    [ $# -gt 0 ] && [[ " $* " != *" $name "* ]] && continue
    dir=$RAW/$raw
    if [[ -f $dir/REVISION && $(cat "$dir/REVISION") == "$revision"* ]]; then echo "$name: have $revision"; continue; fi
    echo "$name: $repo@$revision -> $dir"
    "$PY" - "$repo" "$revision" "$dir" "$files" <<'PY'
import sys
from huggingface_hub import HfApi, snapshot_download
repo, revision, local_dir, files = sys.argv[1:]
sha = HfApi().dataset_info(repo, revision=revision).sha
snapshot_download(repo, repo_type="dataset", revision=sha, local_dir=local_dir,
                  allow_patterns=[files, "README.md"], max_workers=16)
open(f"{local_dir}/REVISION", "w").write(sha + "\n")
PY
done
