# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""IFEval and IFBench: pinned prompt files and the references their scorers need.

Each prompt is sent as one user message in the model's own chat template.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

# Upstream scorer code and data, fetched by scripts/fetch_vendor.py (see vendor/MANIFEST.json).
VENDOR_DIR = Path(__file__).resolve().parent.parent / "vendor"


@dataclass
class Item:
    id: str
    messages: list[dict]
    ref: dict
    meta: dict = field(default_factory=dict)


def _load_jsonl(bench: str, path: Path, source: str) -> list[Item]:
    items = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        items.append(
            Item(
                id=f"{bench}/{r['key']}",
                messages=[{"role": "user", "content": r["prompt"]}],
                ref={
                    "key": r["key"],
                    "instruction_id_list": r["instruction_id_list"],
                    "kwargs": r["kwargs"],
                },
                meta={"source": source},
            )
        )
    return items


def _load_ifeval() -> list[Item]:
    # The prompts exactly as shipped with the reference implementation.
    path = VENDOR_DIR / "instruction_following_eval" / "data" / "input_data.jsonl"
    return _load_jsonl("ifeval", path, "google-research/google-research@e6890f85")


def _load_ifbench() -> list[Item]:
    import ifbench

    # The pinned `ifbench` package's bundled test set, identical (key, prompt, instruction ids, kwargs) to HF
    # allenai/IFBench_test@ed7c1245. The repo's data/IFBench_test.jsonl drops trailing spaces in keys 13 and 19.
    return _load_jsonl(
        "ifbench", ifbench.data_path(), "ifbench package @ allenai/IFBench@48891866"
    )


BENCHMARKS = {"ifeval": _load_ifeval, "ifbench": _load_ifbench}


def load(name: str) -> list[Item]:
    if name not in BENCHMARKS:
        raise ValueError(
            f"unknown benchmark {name!r}; choose from {sorted(BENCHMARKS)}"
        )
    return BENCHMARKS[name]()
