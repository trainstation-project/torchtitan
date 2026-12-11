# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""One file per benchmark.

Each file subclasses ``eval.benchmark.Benchmark`` and registers its
variants; the runner imports every file of this directory. See "Adding a
benchmark" in the README.
"""
