# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Resumable sampling against an OpenAI-compatible (vLLM) chat endpoint.

Every finished sample is appended to samples.jsonl immediately, so a killed run
(e.g. node preemption) loses at most the in-flight requests. Rerunning the same
command skips (problem_id, sample_idx) pairs that are already on disk.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI
from tqdm import tqdm

from .benchmark import Problem


def read_jsonl(path: Path) -> list[dict]:
    """Read records; a torn last line (process killed mid-write) is dropped."""
    if not path.exists():
        return []
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def request_kwargs(sampling: dict) -> dict:
    """OpenAI request kwargs; parameters left as None are not sent (server default)."""
    kwargs = {
        k: sampling[k]
        for k in ("temperature", "top_p", "max_tokens", "presence_penalty")
        if sampling.get(k) is not None
    }
    if sampling.get("extra_body"):
        kwargs["extra_body"] = sampling["extra_body"]
    return kwargs


async def _completion_budget(client, model: str, prompt: str, context_len: int) -> int:
    """Tokens left for the continuation of ``prompt``.

    /v1/completions defaults max_tokens to 16 when it is not sent (unlike chat,
    where vLLM uses the rest of the context), so the budget has to be explicit.
    """
    root = str(client.base_url).rstrip("/").removesuffix("/v1")
    resp = await client._client.post(
        f"{root}/tokenize", json={"model": model, "prompt": prompt}
    )
    resp.raise_for_status()
    return context_len - resp.json()["count"]


async def _request(client, *, api, model, problem, seed, sampling, context_len) -> dict:
    kwargs = request_kwargs(sampling)
    if api == "chat":
        resp = await client.chat.completions.create(
            model=model, messages=problem.messages, n=1, seed=seed, **kwargs
        )
        choice = resp.choices[0]
        msg = choice.message
        out = {
            "prompt": problem.messages,
            "content": msg.content or "",
            "reasoning": getattr(msg, "reasoning_content", None)
            or getattr(msg, "reasoning", None),
        }
    else:
        # Chat-only knobs make no sense for raw completion.
        extra = {
            k: v
            for k, v in (kwargs.pop("extra_body", None) or {}).items()
            if k != "chat_template_kwargs"
        }
        if "max_tokens" not in kwargs:
            budget = await _completion_budget(
                client, model, problem.completion_prompt, context_len
            )
            if budget < 1:
                return {
                    "prompt": problem.completion_prompt,
                    "content": "",
                    "reasoning": None,
                    "finish_reason": "request_error",
                    "prompt_tokens": context_len - budget,
                    "completion_tokens": None,
                    "error": f"prompt does not fit the {context_len}-token context",
                }
            kwargs["max_tokens"] = budget
        resp = await client.completions.create(
            model=model,
            prompt=problem.completion_prompt,
            n=1,
            seed=seed,
            stop=problem.completion_stop or None,
            extra_body=extra or None,
            **kwargs,
        )
        choice = resp.choices[0]
        hit_stop = (
            choice.finish_reason == "stop"
            and getattr(choice, "stop_reason", None) is not None
        )
        out = {
            "prompt": problem.completion_prompt,
            "content": problem.completion_prefix
            + choice.text
            + (problem.completion_suffix if hit_stop else ""),
            "raw_completion": choice.text,
            "reasoning": None,
        }
    out.update(
        finish_reason=choice.finish_reason,
        prompt_tokens=resp.usage.prompt_tokens if resp.usage else None,
        completion_tokens=resp.usage.completion_tokens if resp.usage else None,
    )
    return out


async def _sample_one(
    client,
    sem,
    *,
    api,
    model,
    problem,
    sample_idx,
    sampling,
    context_len,
    max_retries=8,
):
    seed = sampling["seed"] + sample_idx if sampling.get("seed") is not None else None
    ident = {"problem_id": problem.problem_id, "sample_idx": sample_idx, "seed": seed}
    async with sem:
        for attempt in range(max_retries):
            try:
                t0 = time.time()
                out = await _request(
                    client,
                    api=api,
                    model=model,
                    problem=problem,
                    seed=seed,
                    sampling=sampling,
                    context_len=context_len,
                )
                return {**ident, **out, "latency_s": round(time.time() - t0, 2)}
            except (APIConnectionError, APITimeoutError) as e:
                err = e
            except APIStatusError as e:
                if e.status_code == 400:
                    # Typically: the prompt does not fit the context window. Record it
                    # as a failed sample instead of aborting the whole run.
                    return {
                        **ident,
                        "prompt": problem.messages
                        if api == "chat"
                        else problem.completion_prompt,
                        "content": "",
                        "reasoning": None,
                        "finish_reason": "request_error",
                        "error": str(e)[:1000],
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "latency_s": 0.0,
                    }
                if e.status_code < 500 and e.status_code != 429:
                    raise
                err = e
            print(
                f"[generate] {problem.problem_id}#{sample_idx}: attempt {attempt + 1} failed after "
                f"{time.time() - t0:.0f}s ({err!r}); retrying",
                flush=True,
            )
            await asyncio.sleep(min(60, 2**attempt))
        raise RuntimeError(f"giving up on {problem.problem_id}#{sample_idx}: {err!r}")


async def generate(
    problems: list[Problem],
    *,
    out_path: Path,
    base_url: str,
    model: str,
    api: str,
    num_samples: int,
    sampling: dict,
    concurrency: int,
    request_timeout: float,
) -> None:
    done = {(r["problem_id"], r["sample_idx"]) for r in read_jsonl(out_path)}
    todo = [
        (p, i)
        for p in problems
        for i in range(num_samples)
        if (p.problem_id, i) not in done
    ]
    print(f"[generate] {len(done)} samples on disk, {len(todo)} to go -> {out_path}")
    if not todo:
        return
    client = AsyncOpenAI(
        base_url=base_url,
        api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        timeout=request_timeout,
        max_retries=0,
    )
    try:
        served = {m.id: m for m in (await client.models.list()).data}
        if model not in served:
            raise ValueError(f"{base_url} serves {sorted(served)}, not {model!r}")
        context_len = served[model].max_model_len
        sem = asyncio.Semaphore(concurrency)
        tasks = [
            asyncio.create_task(
                _sample_one(
                    client,
                    sem,
                    api=api,
                    model=model,
                    problem=p,
                    sample_idx=i,
                    sampling=sampling,
                    context_len=context_len,
                )
            )
            for p, i in todo
        ]
        with tqdm(total=len(tasks), desc="generate") as bar:
            for fut in asyncio.as_completed(tasks):
                append_jsonl(out_path, await fut)
                bar.update(1)
    finally:
        await client.close()
