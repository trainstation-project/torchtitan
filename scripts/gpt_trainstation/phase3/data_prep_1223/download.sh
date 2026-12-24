#!/bin/bash
# Download the files of every row of sets.tsv into $RAW/<repository name> at the row's pinned revision (HF_TOKEN in
# the environment for the private trainstation-project datasets). A row whose REVISION.<name> file there starts
# with the pinned revision is skipped.
#   bash download.sh [name ...]
. "$(dirname "$0")/common.sh"
sets all | while IFS=$'\t' read -r name kind copies repo revision files max_tokens options; do
    [ $# -gt 0 ] && [[ " $* " != *" $name "* ]] && continue
    dir=$RAW/${repo##*/}
    if [[ -f $dir/REVISION.$name && $(cat "$dir/REVISION.$name") == "$revision"* ]]; then
        echo "$name: have $revision"
        continue
    fi
    echo "$name: $repo@$revision -> $dir"
    "$PY" - "$repo" "$revision" "$dir" "$files" "$name" <<'PY'
import sys
from huggingface_hub import HfApi, snapshot_download
repo, revision, local_dir, files, name = sys.argv[1:]
sha = HfApi().dataset_info(repo, revision=revision).sha
snapshot_download(repo, repo_type="dataset", revision=sha, local_dir=local_dir,
                  allow_patterns=[files, "README.md"], max_workers=16)
open(f"{local_dir}/REVISION.{name}", "w").write(sha + "\n")
PY
done
