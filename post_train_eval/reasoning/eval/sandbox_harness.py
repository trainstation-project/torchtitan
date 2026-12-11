# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Runs untrusted solution code against test cases. Stdlib only.

Executed inside the chroot sandbox as an unprivileged user (see sandbox.py).
Reads one job as JSON on stdin and prints one JSON result line on stdout.
Mirrors the checking logic of lcb_runner/evaluation/testing_util.py: stop at the
first failing test, per-test timeout, line-wise output comparison with a
Decimal fallback for stdin problems, and == on parsed JSON for functional ones.
A third test type, "exit_code", is for assert-style tests of other benchmarks:
the program must exit with status 0 on every input.
"""

import json
import signal
import subprocess
import sys
from decimal import Decimal, InvalidOperation

# Prepended to every solution, as in lcb_runner.
IMPORT_HEADER = """from string import *
from re import *
from datetime import *
from collections import *
from heapq import *
from bisect import *
from copy import *
from math import *
from random import *
from statistics import *
from itertools import *
from functools import *
from operator import *
from io import *
from sys import *
from json import *
from builtins import *
from typing import *
import string
import re
import datetime
import collections
import heapq
import bisect
import copy
import math
import random
import statistics
import itertools
import functools
import operator
import io
import sys
import json
sys.setrecursionlimit(50000)
"""


class _Timeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _Timeout()


def _lines(text):
    return [line.strip() for line in text.strip().split("\n")]


def _decimals(tokens):
    try:
        return [Decimal(t) for t in tokens]
    except (InvalidOperation, ValueError):
        return None


def stdio_match(pred, expected):
    pl, el = _lines(pred), _lines(expected)
    if len(pl) != len(el):
        return False
    for p, e in zip(pl, el):
        if p == e:
            continue
        pt, et = p.split(), e.split()
        if pt == et:
            continue
        pd, ed = _decimals(pt), _decimals(et)
        if pd is None or ed is None or pd != ed:
            return False
    return True


def run_stdio(code, inputs, outputs, timeout):
    program = IMPORT_HEADER + code
    for i, (inp, out) in enumerate(zip(inputs, outputs)):
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", program],
                input=inp,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "num_passed": i, "error": "timeout"}
        if proc.returncode != 0:
            return {
                "passed": False,
                "num_passed": i,
                "error": "runtime_error",
                "detail": proc.stderr[-500:],
            }
        if not stdio_match(proc.stdout, out):
            return {"passed": False, "num_passed": i, "error": "wrong_answer"}
    return {"passed": True, "num_passed": len(inputs)}


def run_exit_code(code, inputs, timeout):
    """Assert-style tests: the program must exit with status 0 on every input."""
    for i, inp in enumerate(inputs):
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                input=inp,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "num_passed": i, "error": "timeout"}
        if proc.returncode != 0:
            return {
                "passed": False,
                "num_passed": i,
                "error": "runtime_error",
                "detail": proc.stderr[-500:],
            }
    return {"passed": True, "num_passed": len(inputs)}


def _normalize(x):
    if isinstance(x, tuple):
        return [_normalize(v) for v in x]
    if isinstance(x, list):
        return [_normalize(v) for v in x]
    return x


def run_functional(code, fn_name, inputs, outputs, timeout):
    signal.signal(signal.SIGALRM, _on_alarm)
    namespace = {"__name__": "__solution__"}
    try:
        signal.alarm(timeout)
        exec(IMPORT_HEADER + code, namespace)
        signal.alarm(0)
        if "Solution" in namespace:
            method = getattr(namespace["Solution"](), fn_name)
        else:
            method = namespace[fn_name]
    except BaseException as e:  # noqa: B036 -- untrusted code may raise anything
        signal.alarm(0)
        return {
            "passed": False,
            "num_passed": 0,
            "error": "compile_error",
            "detail": repr(e)[:500],
        }
    for i, (inp, out) in enumerate(zip(inputs, outputs)):
        try:
            args = [json.loads(line) for line in inp.split("\n")]
            expected = json.loads(out)
            signal.alarm(timeout)
            result = method(*args)
            signal.alarm(0)
        except _Timeout:
            return {"passed": False, "num_passed": i, "error": "timeout"}
        except BaseException as e:  # noqa: B036
            signal.alarm(0)
            return {
                "passed": False,
                "num_passed": i,
                "error": "runtime_error",
                "detail": repr(e)[:500],
            }
        if _normalize(result) != _normalize(expected):
            return {"passed": False, "num_passed": i, "error": "wrong_answer"}
    return {"passed": True, "num_passed": len(inputs)}


def main():
    job = json.loads(sys.stdin.read())
    # Per-job secret from the grader: solution output cannot forge a result line
    # without knowing it. (Functional-mode code shares this process, so code that
    # deliberately walks interpreter frames could still find it.)
    nonce = job.pop("nonce")
    if job["testtype"] == "functional":
        res = run_functional(
            job["code"], job["fn_name"], job["inputs"], job["outputs"], job["timeout"]
        )
    elif job["testtype"] == "exit_code":
        res = run_exit_code(job["code"], job["inputs"], job["timeout"])
    else:
        res = run_stdio(job["code"], job["inputs"], job["outputs"], job["timeout"])
    res["num_tests"] = len(job["inputs"])
    # The solution may have replaced sys.stdout; write to fd 1 directly.
    out = open(1, "w", closefd=False)
    out.write("\n__RESULT_" + nonce + "__" + json.dumps(res) + "\n")
    out.flush()


if __name__ == "__main__":
    main()
