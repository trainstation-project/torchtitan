# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compare the logged training losses of my IF run with a SkyRL reference log, in windows of steps.
usage: cmp_if_curve.py <my log> <reference .out> [window]"""
import re, sys
from collections import defaultdict

ansi = re.compile(r"\x1b\[[0-9;]*m")


def mine(p):
    d = {}
    for l in open(p, errors="replace"):
        l = ansi.sub("", l)
        m = re.search(r" step: +(\d+) +loss: +([\d.]+) +grad_norm: +([\d.]+)", l)
        if m and "validate" not in l:
            d[int(m[1])] = (float(m[2]), float(m[3]))
    return d


def ref(p):
    d = {}
    for l in open(p, errors="replace"):
        m = re.search(r"Step (\d+): loss=([\d.]+), grad_norm=([\d.]+)", l)
        if m:
            d[int(m[1])] = (float(m[2]), float(m[3]))
    return d


a, b = mine(sys.argv[1]), ref(sys.argv[2])
w = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
steps = sorted(set(a) & set(b))
print("common logged steps", len(steps), "last", steps[-1])
acc = defaultdict(list)
for s in steps:
    acc[(s - 1) // w].append((a[s][0], b[s][0], a[s][1], b[s][1]))
print("window        n   mine    ref   diff | grad mine  ref")
for k in sorted(acc):
    r = acc[k]
    n = len(r)
    f = lambda i: sum(x[i] for x in r) / n
    print(
        f"{k*w+1:6d}-{(k+1)*w:6d} {n:3d} {f(0):.4f} {f(1):.4f} {f(0)-f(1):+.4f} | {f(2):.3f} {f(3):.3f}"
    )
for s in steps[:8] + steps[-4:]:
    print(s, a[s], b[s])
