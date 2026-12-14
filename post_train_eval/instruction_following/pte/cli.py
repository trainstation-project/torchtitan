# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Entrypoint: `pte serve-cmd | gen | score`.

    SERVE=$(uv run pte serve-cmd --model qwen3.5-4b --port 8000)    # start $SERVE, wait for /health
    uv run pte gen --model qwen3.5-4b --bench ifeval --n 5 --port 8000 --out runs --serve-cmd "$SERVE"
    uv run pte score --run runs/qwen3.5-4b/ifeval/seed0_n5_max32768
"""

import argparse
import asyncio
import datetime
import hashlib
import json
import os
import string
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import yaml

from pte import benchmarks, score, stats
from pte.generate import generate

ROOT = Path(__file__).resolve().parent.parent
# Configs write machine-specific paths (vLLM reasoning-parser plugins) as ${PTE_PLUGIN_DIR}; see README.md, Setup.
PLUGIN_DIR = os.environ.get("PTE_PLUGIN_DIR", str(ROOT / "plugins"))
# One output budget for every model: 32,768 tokens, the minimum every reference model card recommends.
MAX_TOKENS = 32768


def _model_cfg(key: str) -> dict:
    cfgs = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())
    # Local checkpoints live in a separate, gitignored file: `local_path` instead of hf_id + revision.
    local = ROOT / "configs" / "local_models.yaml"
    if local.exists():
        extra = yaml.safe_load(local.read_text()) or {}
        if set(extra) & set(cfgs):
            raise ValueError(
                f"model keys defined twice: {sorted(set(extra) & set(cfgs))}"
            )
        cfgs |= extra
    if key not in cfgs:
        raise ValueError(f"unknown model {key!r}; choose from {sorted(cfgs)}")
    return cfgs[key]


def _fingerprint(path: str) -> dict[str, str]:
    """sha256 of every file in a local checkpoint dir, so a score is tied to exact weights and tokenizer files."""
    out = {}
    for f in sorted(Path(path).iterdir()):
        if f.is_file():
            h = hashlib.sha256()
            with f.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    h.update(chunk)
            out[f.name] = h.hexdigest()
    return out


def _serve_cmd(key: str, port: int) -> list[str]:
    cfg = _model_cfg(key)
    vllm_args = [
        string.Template(a).safe_substitute(PTE_PLUGIN_DIR=PLUGIN_DIR)
        for a in cfg["vllm_args"]
    ]
    model = (
        [cfg["local_path"]]
        if "local_path" in cfg
        else [cfg["hf_id"], "--revision", cfg["revision"]]
    )
    # Prefix caching stays off: with it on, long-running servers garbled outputs (README.md, Caveats).
    return [
        "vllm",
        "serve",
        *model,
        "--served-model-name",
        key,
        "--port",
        str(port),
        *vllm_args,
        "--no-enable-prefix-caching",
    ]


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _run_dir(args) -> Path:
    run_name = f"seed{args.seed}_n{args.n}_max{MAX_TOKENS}"
    if args.limit:
        # Smoke runs get their own directory so they can never mix into a full run.
        run_name += f"_smoke{args.limit}"
    return (Path(args.out) / args.model / args.bench / run_name).resolve()


def cmd_gen(args) -> None:
    run_dir = _run_dir(args)
    if args.print_run_dir:
        print(run_dir)
        return
    cfg = _model_cfg(args.model)
    items = benchmarks.load(args.bench)
    if args.limit:
        items = items[: args.limit]
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "meta.json").exists():
        prev = json.loads((run_dir / "meta.json").read_text())
        if prev["model"] != cfg:
            raise ValueError(
                f"{run_dir} was generated with a different model config; use a new --out or delete it"
            )
    with urllib.request.urlopen(
        args.base_url.removesuffix("/v1") + "/version", timeout=10
    ) as r:
        server_version = json.loads(r.read())
    meta = {
        "model_key": args.model,
        "model": cfg,
        "benchmark": args.bench,
        "num_items": len(items),
        "n": args.n,
        "seed": args.seed,
        "max_tokens": MAX_TOKENS,
        "vllm_server_version": server_version,
        "serve_cmd": args.serve_cmd,
        "local_fingerprint": _fingerprint(cfg["local_path"])
        if "local_path" in cfg
        else None,
        "post_train_eval_commit": _git_commit(),
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    asyncio.run(
        generate(
            items,
            run_dir / "generations.jsonl",
            base_url=args.base_url,
            model=args.model,
            n=args.n,
            seed=args.seed,
            max_tokens=MAX_TOKENS,
            sampling=cfg["sampling"],
            chat_template_kwargs=cfg["chat_template_kwargs"],
            concurrency=args.concurrency,
        )
    )


def cmd_score(args) -> None:
    run_dir = Path(args.run)
    meta = json.loads((run_dir / "meta.json").read_text())
    bench = meta["benchmark"]
    items = {it.id: it for it in benchmarks.load(bench)}
    gens = [
        json.loads(line)
        for line in (run_dir / "generations.jsonl").read_text().splitlines()
    ]
    gens.sort(key=lambda g: g["id"])
    num_samples = len(gens[0]["samples"])
    if any(len(g["samples"]) != num_samples for g in gens):
        raise ValueError("generations have differing numbers of samples")
    if len(gens) != meta["num_items"]:
        raise ValueError(
            f"run is incomplete: {len(gens)}/{meta['num_items']} items generated"
        )
    item_list = [items[g["id"]] for g in gens]

    scorer = score.score_ifeval if bench == "ifeval" else score.score_ifbench
    # per_sample[j] = list of per-item score dicts for sample j
    per_sample = [
        scorer(item_list, [g["samples"][j]["content"] for g in gens])
        for j in range(num_samples)
    ]

    truncated = np.array(
        [[s["finish_reason"] == "length" for s in g["samples"]] for g in gens],
        dtype=float,
    )
    thinking = np.array(
        [[bool(s["reasoning"]) for s in g["samples"]] for g in gens], dtype=float
    )
    summary = {
        "benchmark": bench,
        "model_key": meta["model_key"],
        "truncation_rate": float(truncated.mean()),
        "thinking_rate": float(
            thinking.mean()
        ),  # share of samples with non-empty reasoning
        "metrics": {},
    }

    def if_metrics(rows: list[int]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        def mat(f):
            return np.array(
                [[f(per_sample[j][i]) for j in range(num_samples)] for i in rows],
                dtype=float,
            )

        num_inst = mat(lambda r: len(r["inst_strict"]))
        return {
            "prompt_strict": (
                mat(lambda r: r["prompt_strict"]),
                np.ones_like(num_inst),
            ),
            "prompt_loose": (mat(lambda r: r["prompt_loose"]), np.ones_like(num_inst)),
            "inst_strict": (mat(lambda r: sum(r["inst_strict"])), num_inst),
            "inst_loose": (mat(lambda r: sum(r["inst_loose"])), num_inst),
        }

    # avg_of_4 = Meta's Llama 3.2 card metric "Avg(Prompt/Instruction acc Loose/Strict)" (eval_details.md).
    summary["metrics"] = stats.summarize_ratios(
        if_metrics(list(range(len(gens)))),
        means_of={
            "avg_of_4": ["prompt_strict", "prompt_loose", "inst_strict", "inst_loose"]
        }
        if bench == "ifeval"
        else None,
    )
    if bench == "ifeval":
        keep = [
            i
            for i, it in enumerate(item_list)
            if it.ref["key"] not in score.IFEVAL_NONDETERMINISTIC_KEYS
        ]
        excl = stats.summarize_ratios(if_metrics(keep))
        for m in ("prompt_strict", "prompt_loose"):
            summary["metrics"][f"{m}_excl_nondeterministic_keys"] = excl[m]

    with (run_dir / "scores.jsonl").open("w") as f:
        for i, g in enumerate(gens):
            f.write(
                json.dumps(
                    {
                        "id": g["id"],
                        "scores": [per_sample[j][i] for j in range(num_samples)],
                    }
                )
                + "\n"
            )
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "metrics"}))
    for name, s in summary["metrics"].items():
        ci = (
            f" ci95=[{100 * s['ci95'][0]:.1f}, {100 * s['ci95'][1]:.1f}]"
            if "ci95" in s
            else ""
        )
        ci += (
            f" run_std={100 * s['run_std']:.2f}" if s.get("run_std") is not None else ""
        )
        print(f"  {name}: {100 * s['mean']:.2f}{ci}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="pte")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("serve-cmd", help="print the vLLM server command for a model")
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, default=8000)
    p = sub.add_parser(
        "gen", help="generate n samples per prompt from a running server"
    )
    p.add_argument("--model", required=True)
    p.add_argument("--bench", required=True, choices=sorted(benchmarks.BENCHMARKS))
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--host", default="localhost")
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="first N items only (smoke tests; never for reported numbers)",
    )
    p.add_argument(
        "--serve-cmd",
        help="the exact command the server was started with, recorded in meta.json",
    )
    p.add_argument(
        "--print-run-dir",
        action="store_true",
        help="print the run dir these arguments write to and exit",
    )
    p = sub.add_parser("score", help="score a run dir and write summary.json")
    p.add_argument("--run", required=True)
    args = ap.parse_args()
    if args.cmd == "serve-cmd":
        print(" ".join(_serve_cmd(args.model, args.port)))
    elif args.cmd == "gen":
        if not args.print_run_dir and not args.serve_cmd:
            ap.error(
                "gen: --serve-cmd is required (the exact server command, recorded in meta.json)"
            )
        args.base_url = f"http://{args.host}:{args.port}/v1"
        cmd_gen(args)
    else:
        cmd_score(args)


if __name__ == "__main__":
    main()
