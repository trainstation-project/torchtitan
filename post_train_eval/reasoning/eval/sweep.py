# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run every (model, benchmark) pair, packing models onto the node's GPUs.

Each model gets its own vLLM server pinned to ``num_gpus`` GPUs (one for the
small models here), so up to 8 models are served and evaluated at the same
time. A model's server is shut down as soon as its benchmarks are done and the
GPUs go to the next model in the queue.

Rerunning is safe: finished benchmarks are skipped and partial ones resume
from the samples already on disk. On SIGTERM (node preemption) all servers and
clients are stopped; nothing else needs saving because samples are written as
they complete.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path

from .benchmark import BENCHMARKS
from .generate import read_jsonl
from .models import MODELS, ModelSpec
from .scoring import final_answer_text, grade_sample, sample_score

BASE_PORT = 8100
# The servers use the system vLLM of the image, not the eval client's venv.
VLLM_BIN = os.environ.get("VLLM_BIN", "/usr/local/bin/vllm")
HF_TOKEN_PATH = Path(os.environ.get("HF_TOKEN_PATH", Path.home() / ".hf_token"))

_children: list[subprocess.Popen] = []
_children_lock = threading.Lock()
_stopping = threading.Event()


class GpuPool:
    """Hands out GPU ids; a request for several is granted all at once or waits,
    so a multi-GPU model never sits on part of its allocation."""

    def __init__(self, gpus: list[int]) -> None:
        self._free = list(gpus)
        self._cond = threading.Condition()

    def acquire(self, n: int) -> list[int]:
        with self._cond:
            self._cond.wait_for(lambda: len(self._free) >= n)
            taken, self._free = self._free[:n], self._free[n:]
            return taken

    def release(self, gpus: list[int]) -> None:
        with self._cond:
            self._free = sorted(self._free + gpus)
            self._cond.notify_all()


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}Z] {msg}", flush=True)


def _spawn(cmd: list[str], *, env: dict, log_path: Path) -> subprocess.Popen:
    log = open(log_path, "a")
    log.write(
        f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}Z {' '.join(cmd)}\n"
    )
    log.flush()
    proc = subprocess.Popen(
        cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    )
    with _children_lock:
        _children.append(proc)
    return proc


def _stop(proc: subprocess.Popen, grace_s: float = 30) -> None:
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(grace_s)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    with _children_lock:
        if proc in _children:
            _children.remove(proc)


def _healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            return r.status == 200
    except OSError:
        return False


def is_complete(run_dir: Path, num_samples: int) -> bool:
    path = run_dir / "summary.json"
    if not path.exists():
        return False
    s = json.loads(path.read_text())
    return bool(s["complete"]) and s["num_samples"] == num_samples


def has_hf_token() -> bool:
    return bool(os.environ.get("HF_TOKEN")) or HF_TOKEN_PATH.exists()


def serve_command(spec: ModelSpec, port: int) -> list[str]:
    cmd = [
        VLLM_BIN,
        "serve",
        spec.repo,
        "--revision",
        spec.revision,
        "--served-model-name",
        spec.name,
        "--max-model-len",
        str(spec.max_model_len),
        "--gpu-memory-utilization",
        "0.90",
        "--generation-config",
        "vllm",
        "--enable-prefix-caching",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *spec.serve_args,
    ]
    if spec.num_gpus > 1:
        cmd += ["--data-parallel-size", str(spec.num_gpus)]
    return cmd


def client_command(
    spec: ModelSpec, port: int, args, benchmarks: list[str]
) -> list[str]:
    s = spec.sampling
    cmd = [
        sys.executable,
        "-m",
        "eval",
        "run",
        "--benchmarks",
        ",".join(benchmarks),
        "--model",
        spec.name,
        "--api",
        spec.api,
        "--base-url",
        f"http://127.0.0.1:{port}/v1",
        "--output-root",
        str(args.output_root),
        "--num-samples",
        str(args.num_samples),
        "--concurrency",
        str(args.concurrency),
        "--temperature",
        str(s["temperature"]),
    ]
    if "top_p" in s:
        cmd += ["--top-p", str(s["top_p"])]
    if "presence_penalty" in s:
        cmd += ["--presence-penalty", str(s["presence_penalty"])]
    if s.get("extra_body"):
        cmd += ["--extra-body", json.dumps(s["extra_body"])]
    return cmd


def run_model(spec: ModelSpec, gpu_pool: GpuPool, args, results: dict) -> None:
    benchmarks = [
        b
        for b in args.benchmarks.split(",")
        if not is_complete(args.output_root / spec.name / b, args.num_samples)
    ]
    if not benchmarks:
        results[spec.name] = "already complete"
        return
    gpus = gpu_pool.acquire(spec.num_gpus)
    server = None
    try:
        if _stopping.is_set():
            return
        port = BASE_PORT + gpus[0]
        # Servers use the image's system vLLM, not the eval client's venv.
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        env["PATH"] = os.pathsep.join(
            p for p in env["PATH"].split(os.pathsep) if ".venv" not in p
        )
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
        if HF_TOKEN_PATH.exists():
            env["HF_TOKEN_PATH"] = str(HF_TOKEN_PATH)
        _log(f"{spec.name}: serving on GPU {gpus} port {port}")
        server = _spawn(
            serve_command(spec, port),
            env=env,
            log_path=args.log_dir / f"vllm_{spec.name}.log",
        )
        deadline = time.time() + args.startup_timeout
        while not _healthy(port):
            if server.poll() is not None:
                results[spec.name] = f"vllm exited with code {server.returncode}"
                return
            if time.time() > deadline or _stopping.is_set():
                results[spec.name] = "vllm startup timed out or sweep stopped"
                return
            time.sleep(5)
        _log(f"{spec.name}: server ready, running {benchmarks}")
        client = _spawn(
            client_command(spec, port, args, benchmarks),
            env=dict(os.environ),
            log_path=args.log_dir / f"eval_{spec.name}.log",
        )
        rc = client.wait()
        _stop(client)
        results[spec.name] = "done" if rc == 0 else f"eval client exited with code {rc}"
    finally:
        if server is not None:
            _stop(server)
        gpu_pool.release(gpus)
        _log(f"{spec.name}: {results.get(spec.name, 'stopped')}; released GPU {gpus}")


def cmd_sweep(args) -> None:
    names = args.models.split(",") if args.models else list(MODELS)
    unknown = [n for n in names if n not in MODELS]
    if unknown:
        raise ValueError(f"unknown models {unknown}; choose from {list(MODELS)}")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}
    specs = []
    for n in names:
        if MODELS[n].gated and not has_hf_token():
            results[
                n
            ] = f"SKIPPED: gated repo, set HF_TOKEN or write the token to {HF_TOKEN_PATH}"
            _log(f"{n}: {results[n]}")
        else:
            specs.append(MODELS[n])

    gpus = [int(g) for g in args.gpus.split(",")]
    too_big = [s.name for s in specs if s.num_gpus > len(gpus)]
    if too_big:
        raise ValueError(
            f"{too_big} need more GPUs than the {len(gpus)} given in --gpus"
        )
    gpu_pool = GpuPool(gpus)

    def on_signal(signum, frame):
        _log(f"signal {signum}: stopping servers and clients")
        _stopping.set()
        with _children_lock:
            procs = list(_children)
        for p in procs:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    threads = [
        threading.Thread(target=run_model, args=(s, gpu_pool, args, results))
        for s in specs
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    _log("sweep finished:")
    for n in names:
        _log(f"  {n}: {results.get(n, 'stopped')}")


def cmd_status(args) -> None:
    """Progress of every run under --output-root, from the files alone."""
    print(
        f"{'model':26s} {'benchmark':10s} {'generated':>11s} {'scored':>7s} {'pass@1':>7s} "
        f"{'std':>5s} {'trunc':>6s} {'tok/sample':>10s}  state"
    )
    for cfg_path in sorted(args.output_root.glob("*/*/config.json")):
        run_dir = cfg_path.parent
        cfg = json.loads(cfg_path.read_text())
        total = cfg["num_problems"] * cfg["num_samples"]
        samples = read_jsonl(run_dir / "samples.jsonl")
        scores = read_jsonl(run_dir / "scores.jsonl")
        summ = (
            json.loads((run_dir / "summary.json").read_text())
            if (run_dir / "summary.json").exists()
            else {}
        )
        done = (
            bool(summ.get("complete")) and summ.get("num_samples") == cfg["num_samples"]
        )
        toks = [
            s["completion_tokens"]
            for s in samples
            if s.get("completion_tokens") is not None
        ]
        trunc = sum(s["finish_reason"] == "length" for s in samples) / max(
            1, len(samples)
        )
        state = (
            "DONE" if done else ("scoring" if len(samples) >= total else "generating")
        )
        print(
            f"{run_dir.parent.name:26s} {cfg['benchmark']:10s} {len(samples):>5d}/{total:<5d} "
            f"{len(scores):>7d} {str(summ.get('pass@1', '-')) if done else '-':>7s} "
            f"{str(summ.get('pass@1_std_over_runs', '-')) if done else '-':>5s} "
            f"{trunc:>6.2f} {round(sum(toks) / len(toks)) if toks else 0:>10d}  {state}"
        )


def _cell(run_dir: Path, by_id: dict | None) -> tuple[str, str]:
    """(score text, detail text) for one model x benchmark run directory."""
    if not (run_dir / "config.json").exists():
        return "not started", ""
    cfg = json.loads((run_dir / "config.json").read_text())
    total = cfg["num_problems"] * cfg["num_samples"]
    samples = read_jsonl(run_dir / "samples.jsonl")
    trunc = sum(s["finish_reason"] == "length" for s in samples) / max(1, len(samples))
    detail = f"{len(samples)}/{total}, trunc {100 * trunc:.0f}%"
    summ_path = run_dir / "summary.json"
    summ = json.loads(summ_path.read_text()) if summ_path.exists() else {}
    if summ.get("complete") and summ.get("num_samples") == cfg["num_samples"]:
        return f"{summ['pass@1']:.1f} +- {summ['pass@1_std_over_runs']:.1f}", detail
    if by_id is not None and samples:
        # Provisional: only the samples finished so far, which skew towards
        # short (easy) generations, so this overestimates the final score.
        benchmark = BENCHMARKS[cfg["benchmark"]]
        ok = [
            sample_score(grade_sample(benchmark, s, by_id[s["problem_id"]]))
            for s in samples
        ]
        return f"~{100 * sum(ok) / len(ok):.0f} (partial)", detail
    scores = read_jsonl(run_dir / "scores.jsonl")
    if scores:
        acc = 100 * sum(sample_score(r) for r in scores) / len(scores)
        return f"~{acc:.0f} (scoring {len(scores)}/{total})", detail
    return "running", detail


def cmd_report(args) -> None:
    """Markdown table of reproduced vs. official scores for every model x benchmark."""
    benchmarks = args.benchmarks.split(",")
    by_id = {}
    for b in benchmarks:
        # Unfinished runs get a provisional score where grading is cheap (no sandbox).
        problems = [] if BENCHMARKS[b].uses_sandbox else BENCHMARKS[b].load()
        by_id[b] = {p.problem_id: p for p in problems} or None
    header = ["model"] + [
        f"{b} {col}" for b in benchmarks for col in ("official", "ours", "progress")
    ]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for name in MODELS:
        row = [name]
        for b in benchmarks:
            official = BENCHMARKS[b].official_scores.get(name)
            score, detail = _cell(args.output_root / name / b, by_id[b])
            row += [f"{official}" if official is not None else "-", score, detail]
        print("| " + " | ".join(row) + " |")


def _loopiness(text: str) -> float:
    """Share of the lines in the last 4000 characters that are its most repeated line."""
    lines = [ln.strip()[:60] for ln in text[-4000:].split("\n") if ln.strip()]
    if len(lines) < 8:
        return 0.0
    return Counter(lines).most_common(1)[0][1] / len(lines)


# Audit counts that are reported without a "check" flag.
INFORMATIONAL_CHECKS = ("truncated", "looping tail (>30% repeated lines)")


def cmd_audit(args) -> None:
    """Sanity checks over stored traces: things that would make a score wrong or misleading."""
    for cfg_path in sorted(args.output_root.glob("*/*/config.json")):
        run_dir = cfg_path.parent
        cfg = json.loads(cfg_path.read_text())
        samples = read_jsonl(run_dir / "samples.jsonl")
        if not samples:
            continue
        scores = {
            (r["problem_id"], r["sample_idx"]): r
            for r in read_jsonl(run_dir / "scores.jsonl")
        }
        chat = cfg["api"] == "chat"
        finished = [s for s in samples if s["finish_reason"] == "stop"]
        keys = Counter((s["problem_id"], s["sample_idx"]) for s in samples)
        checks = {
            "duplicate (problem, run) rows": sum(c - 1 for c in keys.values()),
            "request errors": sum(
                s["finish_reason"] == "request_error" for s in samples
            ),
            "truncated": sum(s["finish_reason"] == "length" for s in samples),
            "finished but empty answer": sum(
                not s["content"].strip() for s in finished
            ),
            "think tag left in answer": sum(
                "<think>" in final_answer_text(s) for s in finished
            ),
            "truncated yet scored as pass": sum(
                bool(scores.get((s["problem_id"], s["sample_idx"]), {}).get("passed"))
                for s in samples
                if chat and s["finish_reason"] == "length"
            ),
            "looping tail (>30% repeated lines)": sum(
                _loopiness((s.get("reasoning") or "") + s["content"]) > 0.3
                for s in samples
            ),
        }
        if chat and any(s.get("reasoning") for s in samples):
            checks["finished without reasoning trace"] = sum(
                not s.get("reasoning") for s in finished
            )
        checks.update(
            BENCHMARKS[cfg["benchmark"]].audit(
                [final_answer_text(s) for s in finished], samples, list(scores.values())
            )
        )
        seeds = Counter(s.get("seed") for s in samples)
        print(
            f"## {run_dir.parent.name}/{cfg['benchmark']}  n={len(samples)}  "
            f"context={cfg.get('context_len')}  seeds={sorted(k for k in seeds if k is not None)}"
        )
        for name, value in checks.items():
            # A dict is a breakdown, not a count of problems.
            flagged = (
                value
                and not isinstance(value, dict)
                and name not in INFORMATIONAL_CHECKS
            )
            print(f"   {name}: {value}{'   <-- check' if flagged else ''}")
