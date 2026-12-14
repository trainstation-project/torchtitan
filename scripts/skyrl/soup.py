# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Uniform weight average ("model soup") of HF exports with the same architecture, e.g. seeds of one recipe.

Averages every tensor in fp32 and saves it in the dtype of the first input. Copies every other file (config,
tokenizer, chat template) from the first input and writes MERGE.json (inputs and shard sha256s).

    python -I scripts/skyrl/soup.py OUT_DIR IN_DIR IN_DIR [IN_DIR ...]
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

from safetensors.torch import load_file, save_file


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main(out, ins):
    if len(ins) < 2:
        raise ValueError("need at least two inputs")
    out.mkdir(parents=True, exist_ok=True)
    shards = sorted(p.name for p in ins[0].glob("*.safetensors"))
    for d in ins[1:]:
        if sorted(p.name for p in d.glob("*.safetensors")) != shards:
            raise ValueError(f"shard names differ: {d}")
    for name in shards:
        tensors = [load_file(str(d / name)) for d in ins]
        keys = tensors[0].keys()
        if any(t.keys() != keys for t in tensors[1:]):
            raise ValueError(f"tensor names differ in {name}")
        merged = {}
        for k in keys:
            if any(t[k].shape != tensors[0][k].shape for t in tensors):
                raise ValueError(f"shape differs: {k}")
            acc = tensors[0][k].float()
            for t in tensors[1:]:
                acc = acc + t[k].float()
            merged[k] = (acc / len(tensors)).to(tensors[0][k].dtype).contiguous()
        save_file(merged, str(out / name), metadata={"format": "pt"})
        print(f"merged {name}: {len(keys)} tensors")
    for f in ins[0].iterdir():
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy(f, out / f.name)
    merge = {
        "method": "uniform average (fp32 accumulate)",
        "inputs": [str(d) for d in ins],
        "shards": {n: [sha(d / n) for d in ins] for n in shards},
    }
    (out / "MERGE.json").write_text(json.dumps(merge, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]])
