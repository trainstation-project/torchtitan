# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fetch the upstream IFEval and IFBench scorer files listed in vendor/MANIFEST.json and verify all of them.

Each missing file is downloaded from its repo at the pinned commit and written only if its sha256 matches the
manifest. Files already present are hashed too, so a second run checks the whole vendor/ tree offline.

    uv run python scripts/fetch_vendor.py
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_GITHUB = "https://raw.githubusercontent.com"


def main() -> int:
    manifest = json.loads((ROOT / "vendor" / "MANIFEST.json").read_text())
    num_bad = 0
    for entry in manifest:
        path = ROOT / entry["local_path"]
        fetched = not path.exists()
        if fetched:
            url = f"{RAW_GITHUB}/{entry['repo']}/{entry['commit']}/{entry['upstream_path']}"
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
        else:
            data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            print(
                f"sha256 mismatch: {entry['local_path']}"
                + (" (download not written)" if fetched else "")
            )
            num_bad += 1
        elif fetched:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            print(
                f"fetched {entry['local_path']} <- {entry['repo']}@{entry['commit'][:8]}:{entry['upstream_path']}"
            )
    print(
        f"{len(manifest) - num_bad}/{len(manifest)} vendored files match vendor/MANIFEST.json"
    )
    return 1 if num_bad else 0


if __name__ == "__main__":
    sys.exit(main())
