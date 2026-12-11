# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Generate responses from a vLLM OpenAI-compatible server and save everything needed to audit them.

Each output line is one benchmark item with all of its samples: final answer text, reasoning
text (thinking models; separated by vLLM's reasoning parser), finish_reason, and token usage.
Nothing is post-processed here -- scoring reads these files.
"""

import asyncio
import json
import time
from pathlib import Path

from openai import AsyncOpenAI
from tqdm.asyncio import tqdm_asyncio

from pte.benchmarks import Item


async def _generate_one(
    client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    model: str,
    item: Item,
    *,
    n: int,
    seed: int,
    max_tokens: int,
    sampling: dict,
    chat_template_kwargs: dict,
) -> dict:
    extra_body = {
        k: sampling[k]
        for k in ("top_k", "min_p", "repetition_penalty")
        if k in sampling
    }
    if chat_template_kwargs:
        extra_body["chat_template_kwargs"] = chat_template_kwargs
    async with sem:
        t0 = time.time()
        resp = await client.chat.completions.create(
            model=model,
            messages=item.messages,
            n=n,
            seed=seed,
            max_tokens=max_tokens,
            temperature=sampling["temperature"],
            top_p=sampling.get("top_p", 1.0),
            presence_penalty=sampling.get("presence_penalty", 0.0),
            extra_body=extra_body,
        )
        latency = time.time() - t0
    samples = []
    for choice in sorted(resp.choices, key=lambda c: c.index):
        msg = choice.message
        # `reasoning` is vLLM's reasoning-parser output (not an OpenAI field), the only name vLLM 0.33 returns.
        samples.append(
            {
                "content": msg.content or "",
                "reasoning": getattr(msg, "reasoning", None),
                "finish_reason": choice.finish_reason,
            }
        )
    return {
        "id": item.id,
        "samples": samples,
        "usage": resp.usage.model_dump() if resp.usage else None,
        "latency_s": round(latency, 2),
        "seed": seed,
    }


async def generate(
    items: list[Item],
    out_path: Path,
    *,
    base_url: str,
    model: str,
    n: int,
    seed: int,
    max_tokens: int,
    sampling: dict,
    chat_template_kwargs: dict,
    concurrency: int,
) -> None:
    """Generate `n` samples per item; resumes by skipping item ids already in `out_path`."""
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.read_text().splitlines()}
    # Per-item seed depends only on the item's position in the full benchmark, so resuming
    # a partial run gives every item the same seed it would have had in one pass.
    todo = [(i, it) for i, it in enumerate(items) if it.id not in done]
    print(
        f"{len(done)} items already done, generating {len(todo)} x n={n} -> {out_path}"
    )
    # No client timeout: a request ends when vLLM ends it (stop or max_tokens).
    client = AsyncOpenAI(
        base_url=base_url, api_key="EMPTY", timeout=None, max_retries=0
    )
    sem = asyncio.Semaphore(concurrency)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a") as f:
        tasks = [
            _generate_one(
                client,
                sem,
                model,
                it,
                n=n,
                seed=seed + i,
                max_tokens=max_tokens,
                sampling=sampling,
                chat_template_kwargs=chat_template_kwargs,
            )
            for i, it in todo
        ]
        for coro in tqdm_asyncio.as_completed(tasks, total=len(tasks)):
            rec = await coro
            f.write(json.dumps(rec) + "\n")
            f.flush()
