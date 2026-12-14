# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compare an exported HF folder with the base model: same names, shapes and dtypes; size of the weight change."""
import glob, sys, torch

from safetensors.torch import load_file

a = {}
b = {}
for f in glob.glob(sys.argv[1] + "/*.safetensors"):
    a.update(load_file(f))
for f in glob.glob(sys.argv[2] + "/*.safetensors"):
    b.update(load_file(f))
assert set(a) == set(b), sorted(set(a) ^ set(b))[:5]
bad = [k for k in a if a[k].shape != b[k].shape or a[k].dtype != b[k].dtype]
rel = {
    k: ((a[k].float() - b[k].float()).norm() / b[k].float().norm()).item() for k in a
}
ks = sorted(rel, key=rel.get)
print(len(a), "tensors, mismatched shape/dtype:", bad[:3], "dtype", a[ks[0]].dtype)
print(
    "relative change: min %.2e (%s) median %.2e max %.2e (%s)"
    % (rel[ks[0]], ks[0], rel[ks[len(ks) // 2]], rel[ks[-1]], ks[-1])
)
