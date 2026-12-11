# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Filesystem sandbox for executing model-written code.

The pod has no user/mount namespaces, but it does have CAP_SYS_CHROOT and
CAP_SETUID. So untrusted code runs as a dedicated unprivileged uid inside a chroot that
contains only a copy of the CPython stdlib and its shared libraries. It cannot
see the host filesystem (shared volumes, the repo, credentials). Resource limits cap CPU, memory,
processes and file size. Network is NOT isolated (no netns available).

The chroot lives on local disk (default /tmp/eval-sandbox) and is
rebuilt automatically after a pod restart.
"""

from __future__ import annotations

import json
import os
import queue
import re
import resource
import secrets
import shutil
import signal
import subprocess
import sys
from pathlib import Path

DEFAULT_ROOT = Path(os.environ.get("EVAL_SANDBOX", "/tmp/eval-sandbox"))
SANDBOX_PYTHON = "/usr/bin/python3.12"
STDLIB = Path("/usr/lib/python3.12")
HARNESS_SRC = Path(__file__).with_name("sandbox_harness.py")
STAMP = ".sandbox-ready-v1"


def _shared_libs(binaries: list[Path]) -> set[str]:
    libs = set()
    for b in binaries:
        out = subprocess.run(["ldd", str(b)], capture_output=True, text=True).stdout
        libs.update(re.findall(r"(/\S+\.so[\.\d]*)", out))
    return libs


def build(root: Path = DEFAULT_ROOT) -> Path:
    if (root / STAMP).exists():
        shutil.copy(HARNESS_SRC, root / "harness.py")
        return root
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    os.chmod(root, 0o755)

    shutil.copytree(
        STDLIB,
        root / STDLIB.relative_to("/"),
        symlinks=True,
        ignore=shutil.ignore_patterns(
            "site-packages",
            "dist-packages",
            "test",
            "__pycache__",
            "idlelib",
            "tkinter",
            "ensurepip",
        ),
    )
    py_dst = root / SANDBOX_PYTHON.lstrip("/")
    py_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(os.path.realpath(SANDBOX_PYTHON), py_dst)

    exts = list((STDLIB / "lib-dynload").glob("*.so"))
    for lib in _shared_libs([Path(SANDBOX_PYTHON), *exts]):
        for p in {lib, os.path.realpath(lib)}:
            dst = root / p.lstrip("/")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(os.path.realpath(p), dst)

    dev = root / "dev"
    dev.mkdir()
    for name, major, minor in [
        ("null", 1, 3),
        ("zero", 1, 5),
        ("urandom", 1, 9),
        ("random", 1, 8),
    ]:
        os.mknod(dev / name, 0o666 | 0o020000, os.makedev(major, minor))
        os.chmod(dev / name, 0o666)
    tmp = root / "tmp"
    tmp.mkdir()
    os.chmod(tmp, 0o1777)

    shutil.copy(HARNESS_SRC, root / "harness.py")
    (root / STAMP).touch()
    return root


PR_SET_CHILD_SUBREAPER = 36
# Each concurrent job runs under its own uid from this range, so that a job's
# processes (including ones that called setsid) can all be killed with a
# single kill(-1) issued as that uid, without touching other jobs.
SANDBOX_UID_BASE = 40000
SANDBOX_UID_POOL = 1024


def _preexec(root: str, uid: int, cpu_seconds: int, memory_bytes: int):
    def fn():
        os.setsid()
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
        resource.setrlimit(resource.RLIMIT_NPROC, (256, 256))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.chroot(root)
        os.chdir("/tmp")
        os.setgroups([])
        os.setgid(uid)
        os.setuid(uid)

    return fn


def _kill_uid(uid: int) -> None:
    pid = os.fork()
    if pid == 0:
        try:
            os.setgid(uid)
            os.setuid(uid)
            # kill(-1) as an unprivileged uid hits exactly that uid's processes
            # (and not the caller). Repeat to catch processes forked meanwhile.
            for _ in range(5):
                try:
                    os.kill(-1, signal.SIGKILL)
                except ProcessLookupError:
                    break
        finally:
            os._exit(0)
    os.waitpid(pid, 0)


def _reaper_main(uid: int, wall_timeout: float, memory_bytes: int, root: str) -> None:
    """Root-side wrapper for one job (runs outside the chroot, single-threaded).

    Becomes a child subreaper so orphaned descendants are reparented here instead
    of to PID 1 (``sleep infinity`` in this pod never reaps zombies), runs the
    harness, then kills everything owned by ``uid`` and reaps it.
    """
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    env = {
        "PATH": "/usr/bin",
        "LANG": "C.UTF-8",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "HOME": "/tmp",
    }
    proc = subprocess.Popen(
        [SANDBOX_PYTHON, "-I", "/harness.py"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        preexec_fn=_preexec(root, uid, int(wall_timeout) + 1, memory_bytes),
    )
    timed_out = False
    try:
        out, err = proc.communicate(sys.stdin.buffer.read(), timeout=wall_timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_uid(uid)
        out, err = proc.communicate()
    _kill_uid(uid)
    while True:
        try:
            os.wait()
        except ChildProcessError:
            break
    sys.stdout.buffer.write(out)
    sys.stderr.buffer.write(err[-4000:])
    sys.exit(124 if timed_out else 0)


def run_job(
    job_json: str,
    *,
    uid: int,
    wall_timeout: float,
    root: Path = DEFAULT_ROOT,
    memory_bytes: int = 4 << 30,
) -> tuple[bool, str, str]:
    """Run the harness on one job as ``uid``. Returns (timed_out, stdout, stderr)."""
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            __file__,
            "--reap",
            str(uid),
            str(wall_timeout),
            str(memory_bytes),
            str(root),
        ],
        input=job_json,
        capture_output=True,
        text=True,
    )
    return proc.returncode == 124, proc.stdout, proc.stderr


# Free sandbox uids; a uid is held by exactly one running job.
_free_uids: queue.Queue[int] = queue.Queue()
for _u in range(SANDBOX_UID_POOL):
    _free_uids.put(SANDBOX_UID_BASE + _u)


def run_tests(
    code: str,
    *,
    testtype: str,
    inputs: list[str],
    outputs: list[str] | None = None,
    fn_name: str | None = None,
    per_test_timeout: int = 6,
    max_wall_timeout: int = 300,
) -> dict:
    """Run ``code`` on test cases inside the sandbox; stops at the first failing test.

    Args:
        code: the Python program or function definition to test.
        testtype: "stdin" (the program reads one input, its stdout is compared
            with the output), "functional" (``fn_name`` is called with the JSON
            values of one input, one per line, and its return value is compared
            with the JSON output) or "exit_code" (the program, e.g. a solution
            followed by asserts, gets one input on stdin and must exit with 0).
        inputs: one string per test.
        outputs: expected output per test; not used by "exit_code".
        fn_name: function or ``Solution`` method to call in "functional" tests.
        per_test_timeout: seconds per test.
        max_wall_timeout: cap in seconds on the whole job.

    Returns:
        ``passed``, ``num_passed``, ``num_tests`` and, on failure, ``error``
        (wrong_answer, timeout, runtime_error, compile_error, global_timeout,
        harness_crash) with an optional ``detail``.
    """
    nonce = secrets.token_hex(16)
    job = {
        "nonce": nonce,
        "code": code,
        "testtype": testtype,
        "fn_name": fn_name,
        "inputs": inputs,
        "outputs": outputs,
        "timeout": per_test_timeout,
    }
    wall = min(max_wall_timeout, per_test_timeout * len(inputs) + 10)
    uid = _free_uids.get()
    try:
        timed_out, out, err = run_job(json.dumps(job), uid=uid, wall_timeout=wall)
    finally:
        _free_uids.put(uid)
    marker_text = f"__RESULT_{nonce}__"
    marker = out.rfind(marker_text)
    if marker >= 0:
        return json.loads(out[marker + len(marker_text) :].splitlines()[0])
    error = "global_timeout" if timed_out else "harness_crash"
    return {
        "passed": False,
        "error": error,
        "num_passed": 0,
        "num_tests": len(inputs),
        "detail": err[-500:],
    }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--reap":
        _reaper_main(
            int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
        )
    else:
        print(build(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT))
