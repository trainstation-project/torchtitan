# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Partial downloads of the remaining surveyed trace datasets (public, no token).

    python download_more.py <name> [<name> ...]

Parquet datasets: a few shards spread over the file list (hub cache).
Single large jsonl files: 1 GB byte ranges at evenly spaced offsets, written to
$HF_HOME/partial/<name>/<file>.<k>.part (readers skip the first and
the last line of a part, which are cut). Resumable: finished files are skipped.
"""
import os
import subprocess
import sys

from huggingface_hub import hf_hub_download, HfApi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

PARTIAL = paths.PARTIAL
CHUNK = 1 << 30
SR = "Alibaba-Apsara/Superior-Reasoning-SFT-gpt-oss-120b"
api = HfApi(token=False)


def spread(files, n):
    files = sorted(files)
    if len(files) <= n:
        return files
    return [files[i * len(files) // n] for i in range(n)]


def parquet(repo, prefix, n):
    files = [
        s.rfilename
        for s in api.dataset_info(repo).siblings
        if s.rfilename.startswith(prefix) and s.rfilename.endswith(".parquet")
    ]
    for f in spread(files, n):
        path = hf_hub_download(repo, f, repo_type="dataset", token=False)
        print("ok", repo, f, os.path.getsize(path), flush=True)


def ranges(repo, fname, n, name):
    size = next(
        s.size
        for s in api.dataset_info(repo, files_metadata=True).siblings
        if s.rfilename == fname
    )
    os.makedirs(f"{PARTIAL}/{name}", exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{fname}"
    for k in range(n):
        start = k * (size - CHUNK) // max(1, n - 1) if n > 1 else 0
        end = min(size, start + CHUNK) - 1
        out = f"{PARTIAL}/{name}/{os.path.basename(fname)}.{k}.part"
        if os.path.exists(out) and os.path.getsize(out) == end - start + 1:
            print("have", out, flush=True)
            continue
        subprocess.run(
            [
                "curl",
                "-sSL",
                "--fail",
                "--retry",
                "5",
                "-r",
                f"{start}-{end}",
                "-o",
                out + ".tmp",
                url,
            ],
            check=True,
        )
        os.replace(out + ".tmp", out)
        print("ok", out, os.path.getsize(out), flush=True)


def whole(repo, prefixes):
    """Every file of the repo under one of the prefixes."""
    for f in sorted(
        s.rfilename
        for s in api.dataset_info(repo).siblings
        if s.rfilename.startswith(prefixes)
    ):
        path = hf_hub_download(repo, f, repo_type="dataset", token=False)
        print("ok", repo, f, os.path.getsize(path), flush=True)


JOBS = {
    # test sets and the older Nemotron competitive-programming chain (analysis/code_features.py ...)
    "taco": lambda: whole("BAAI/TACO", ("ALL/",)),
    "code_contests": lambda: whole("deepmind/code_contests", ("data/",)),
    "lcb": lambda: whole("livecodebench/code_generation_lite", ("test",)),
    "nemo_cp": lambda: whole(
        "nvidia/Nemotron-SFT-Competitive-Programming-v2",
        ("data/competitive_programming_python_00.jsonl",),
    ),
    "cf": lambda: parquet("open-r1/codeforces-cots", "solutions_py_decontaminated/", 3),
    "pt_math": lambda: parquet(
        "nvidia/Nemotron-Post-Training-Dataset-v1", "data/math-", 12
    ),
    "pt_code": lambda: parquet(
        "nvidia/Nemotron-Post-Training-Dataset-v1", "data/code-", 24
    ),
    "ot3": lambda: parquet("open-thoughts/OpenThoughts3-1.2M", "data/", 40),
    "mathtrace": lambda: parquet("zhengyiyang2023/MathTrace", "train-", 6),
    "math_v3": lambda: ranges(
        "nvidia/Nemotron-SFT-Math-v3", "data/train.jsonl", 48, "math_v3"
    ),
    "am_math": lambda: ranges(
        "a-m-team/AM-Thinking-v1-Distilled", "math.jsonl", 13, "am_thinking_full"
    ),
    "am_code": lambda: ranges(
        "a-m-team/AM-Thinking-v1-Distilled", "code.jsonl", 14, "am_thinking_full"
    ),
    "kimi_math": lambda: ranges(
        "ianncity/KIMI-K2.5-1000000x", "kimiMath200k.jsonl", 4, "kimi"
    ),
    "kimi_main": lambda: ranges(
        "ianncity/KIMI-K2.5-1000000x", "kimi-k2.5-main.jsonl", 4, "kimi"
    ),
    # round 2 (2026-12-07): full files, overlapping ranges are deduplicated by uuid downstream
    "sr1": lambda: ranges(
        SR, "Superior-Reasoning-SFT-gpt-oss-120b-stage1-train-data.jsonl", 5, "superior"
    ),
    "sr2": lambda: ranges(
        SR,
        "Superior-Reasoning-SFT-gpt-oss-120b-stage2-train-data.jsonl",
        21,
        "superior",
    ),
    "rstar_seed": lambda: parquet("microsoft/rStar-Coder", "seed_sft/", 20),
    "rstar_syn": lambda: parquet("microsoft/rStar-Coder", "synthetic_sft/", 15),
    # whole file (154 GB) in contiguous 1 GB ranges; the 48 spread ranges of "math_v3" stay as run M used them
    "math_v3_full": lambda: ranges(
        "nvidia/Nemotron-SFT-Math-v3", "data/train.jsonl", 156, "math_v3_full"
    ),
    "cascade2_math": lambda: ranges(
        "nvidia/Nemotron-Cascade-2-SFT-Data", "math/math_notool.jsonl", 30, "cascade2"
    ),
    # whole file: 120 one-GB ranges that overlap by about 5 MB (rows cut at a boundary are in the next part)
    "cascade2_math_full": lambda: ranges(
        "nvidia/Nemotron-Cascade-2-SFT-Data",
        "math/math_notool.jsonl",
        120,
        "cascade2_full",
    ),
}

if __name__ == "__main__":
    failed = []
    for job in sys.argv[1:] or JOBS:
        try:
            JOBS[job]()
        except Exception as e:  # keep going: one failed source must not block the others
            failed.append(job)
            print("FAILED", job, type(e).__name__, str(e)[:300], flush=True)
    sys.exit(1 if failed else 0)
