# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Split a listing of JSONL shards into groups, one per Slurm array task.

Reads ``s5cmd --json ls`` output and writes a JSON Lines plan: line ``i`` is
array task ``i``'s group ``{"prefix", "name", "keys", "num_bytes"}``, with keys
relative to ``prefix``. Each group becomes one Megatron ``.bin``/``.idx``
dataset of at most about ``--target-output-gb``, estimated as
``--output-input-ratio`` x the group's compressed input bytes: the shards,
sorted by key (so each source directory stays contiguous), are cut into the
fewest contiguous groups of nearly equal size under that budget.

The default ratio is from the Dolma 3 dolmino 10B mix: 18.35 GB of .jsonl.zst
became a 43.17 GB int32 Kimi ``.bin`` (2.35x). Other data compresses
differently, so check the first group's ``.bin`` size before planning a large
run.

Example:
    s5cmd --json ls 's3://bucket/dolma3/data/*' > listing.jsonl
    python scripts/data/decon_tokenize/plan_groups.py --listing listing.jsonl \\
        --prefix s3://bucket/dolma3/data/ --output plan.jsonl
"""

import argparse
import json
import math

SUFFIXES = (".jsonl.zst", ".jsonl.gz")


def plan_groups(objects: dict[str, int], max_group_bytes: float) -> list[dict]:
    """Cut relative keys (-> compressed bytes), in sorted order, into the fewest
    contiguous, nearly equal groups of at most ``max_group_bytes`` each (a larger
    shard gets a group of its own)."""
    # decon writes every cleaned shard as <dir>/<stem>.jsonl.gz.
    stems = {key.split(".jsonl")[0] for key in objects}
    if len(stems) != len(objects):
        raise ValueError("Some shards differ only in their compression suffix")
    keys = sorted(objects)
    total = sum(objects.values())
    num_groups = max(1, math.ceil(total / max_group_bytes))
    while True:
        parts = [[] for _ in range(num_groups)]
        offset = 0
        for key in keys:
            # Place each shard by its midpoint so parts are contiguous and even.
            midpoint = offset + objects[key] / 2
            part = int(midpoint * num_groups / max(total, 1))
            parts[min(num_groups - 1, part)].append(key)
            offset += objects[key]
        parts = [part for part in parts if part]
        sizes = [sum(objects[key] for key in part) for part in parts]
        if all(
            size <= max_group_bytes or len(part) == 1
            for part, size in zip(parts, sizes)
        ):
            break
        num_groups += 1
    return [
        {"name": f"{index:05d}", "keys": part, "num_bytes": size}
        for index, (part, size) in enumerate(zip(parts, sizes))
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--listing", required=True, help="s5cmd --json ls output")
    parser.add_argument(
        "--prefix", required=True, help="s3://bucket/path/ the listing was made under"
    )
    parser.add_argument("--output", required=True, help="Plan to write (JSON Lines)")
    parser.add_argument(
        "--target-output-gb",
        type=float,
        default=100,
        help="Target .bin size per group, in GiB",
    )
    parser.add_argument(
        "--output-input-ratio",
        type=float,
        default=2.35,
        help="Expected .bin bytes per compressed input byte",
    )
    args = parser.parse_args()
    prefix = args.prefix.rstrip("/") + "/"

    objects, ignored = {}, []
    with open(args.listing) as listing:
        for line in listing:
            entry = json.loads(line)
            if entry.get("type") == "directory":
                continue
            key = entry["key"]
            if not key.startswith(prefix):
                raise ValueError(f"{key} is not under --prefix {prefix}")
            if key.endswith(SUFFIXES):
                objects[key.removeprefix(prefix)] = entry["size"]
            else:
                ignored.append(key)
    if ignored:
        print(f"Warning: ignoring {len(ignored)} objects without {SUFFIXES}:")
        print("  " + "\n  ".join(ignored[:10]))
    if not objects:
        raise ValueError(f"No {SUFFIXES} objects in {args.listing}")

    max_group_bytes = args.target_output_gb * 1024**3 / args.output_input_ratio
    groups = plan_groups(objects, max_group_bytes)
    with open(args.output, "w") as output:
        for group in groups:
            output.write(json.dumps({"prefix": prefix, **group}) + "\n")
    total = sum(objects.values())
    print(
        f"{len(objects)} shards, {total / 1024**3:.1f} GiB "
        f"(~{total * args.output_input_ratio / 1024**3:.0f} GiB of .bin) -> "
        f"{len(groups)} groups in {args.output}; submit with "
        f"sbatch --array=0-{len(groups) - 1}"
    )


if __name__ == "__main__":
    main()
