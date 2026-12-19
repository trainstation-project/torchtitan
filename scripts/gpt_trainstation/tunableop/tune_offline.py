# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tune, in parallel on all GPUs, the GEMMs that a training run recorded but that have no TunableOp result yet.

  python tune_offline.py <recorded untuned glob> <results dir>

Reads <results dir>/results0.csv if present (the entries already tuned), spreads the missing GEMMs over the GPUs (largest
first, each to the least loaded GPU), tunes each GPU's share in its own process, and writes the union to
<results dir>/results<gpu>.csv for every GPU, which is what PYTORCH_TUNABLEOP_FILENAME=<results dir>/results%d.csv
reads in training.
"""
import glob
import multiprocessing as mp
import os
import sys


def flops(line):
    m, n, k = (int(v) for v in line.split(",")[1].split("_")[1:4])
    return m * n * k


def worker(gpu, lines, out_dir):
    os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "1"
    os.environ["PYTORCH_TUNABLEOP_TUNING"] = "1"
    os.environ["PYTORCH_TUNABLEOP_FILENAME"] = os.path.join(
        out_dir, f"offline{gpu}.csv"
    )
    os.environ.pop("PYTORCH_TUNABLEOP_RECORD_UNTUNED", None)
    import torch
    from torch.cuda import tunable

    for line in lines:
        tunable._process_single_offline_gemm(line, gpu)
    torch.cuda.synchronize()  # the results file is written when the process exits


def main():
    recorded, res_dir = sys.argv[1], sys.argv[2]
    tuned = {}
    validators = []
    first = os.path.join(res_dir, "results0.csv")
    for line in open(first) if os.path.exists(first) else []:
        if line.startswith("Validator"):
            validators.append(line)
        elif line.startswith("Gemm"):
            tuned[",".join(line.split(",")[:2])] = line
    todo = sorted(
        {
            ",".join(l.strip().split(",")[:2])
            for f in glob.glob(recorded)
            for l in open(f)
            if l.startswith("Gemm")
        }
        - set(tuned),
        key=flops,
        reverse=True,
    )
    import torch

    n_gpu = torch.cuda.device_count()
    share, load = [[] for _ in range(n_gpu)], [0] * n_gpu
    for line in todo:
        g = load.index(min(load))
        share[g].append(line)
        load[g] += flops(line)
    for g, s in enumerate(share):
        print(f"GPU {g}: {s}", flush=True)
    out_dir = os.path.join(res_dir, "offline")
    os.makedirs(out_dir, exist_ok=True)
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=worker, args=(g, s, out_dir))
        for g, s in enumerate(share)
        if s
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if any(p.exitcode for p in procs):
        sys.exit(f"tuning failed: exit codes {[p.exitcode for p in procs]}")
    for f in sorted(glob.glob(os.path.join(out_dir, "offline*.csv"))):
        for line in open(f):
            if line.startswith("Gemm"):
                tuned[",".join(line.split(",")[:2])] = line
            elif (
                line.startswith("Validator")
                and not os.path.exists(first)
                and line not in validators
            ):
                validators.append(line)
    missing = [t for t in todo if t not in tuned]
    if missing:
        sys.exit(f"no result for {missing}")
    body = "".join(validators) + "".join(tuned[k] for k in sorted(tuned))
    for g in range(n_gpu):
        with open(os.path.join(res_dir, f"results{g}.csv"), "w") as f:
            f.write(body)
    print(
        f"{len(tuned)} tuned GEMMs written to {res_dir}/results0..{n_gpu - 1}.csv",
        flush=True,
    )


if __name__ == "__main__":
    main()
