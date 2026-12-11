# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Models under evaluation: how to serve each one and how to sample from it.

Sampling presets follow each model card's recommendation. A parameter that is
absent from ``sampling`` is not sent, and the servers run with
``--generation-config vllm``, so "absent" means vLLM's neutral default (no
top-k, no penalties) rather than whatever generation_config.json ships.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Reasoning models need room to think: at 32K a large share of AIME samples ran
# out of context inside the reasoning trace. Base models only ramble, so they
# keep the smaller window.
CHAT_CONTEXT = 131072
BASE_CONTEXT = 32768


@dataclass
class ModelSpec:
    name: str
    repo: str
    # "chat" for post-trained models, "completions" for base models (no chat template).
    api: str
    # temperature / top_p / presence_penalty / extra_body (top_k, min_p,
    # repetition_penalty, chat_template_kwargs).
    sampling: dict
    revision: str = "main"
    max_model_len: int = CHAT_CONTEXT
    serve_args: list[str] = field(default_factory=list)
    num_gpus: int = 1
    # Gated on the Hub: needs HF_TOKEN (or HF_TOKEN_PATH) with accepted license.
    gated: bool = False


QWEN35_THINKING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "presence_penalty": 1.5,
    "extra_body": {
        "top_k": 20,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": True},
    },
}
# --language-model-only: skip the vision tower, these evals are text only.
QWEN35_SERVE = ["--reasoning-parser", "qwen3", "--language-model-only"]
K2_SERVE = ["--trust-remote-code", "--dtype", "bfloat16"]

MODELS: dict[str, ModelSpec] = {
    m.name: m
    for m in [
        ModelSpec(
            "k2-horizon-3.7b-post",
            "IFM/K2-Horizon-3.7B",
            "chat",
            {
                "temperature": 1.0,
                "top_p": 0.95,
                "extra_body": {"chat_template_kwargs": {"reasoning_effort": "high"}},
            },
            serve_args=[*K2_SERVE, "--reasoning-parser", "k2_horizon"],
        ),
        ModelSpec(
            # Final pretraining checkpoint (step 1.1M); trained with an 8K context.
            "k2-horizon-3.7b-pretrain",
            "IFM/K2-Horizon-3.7B",
            "completions",
            {"temperature": 0.0},
            revision="pretrain_1100000",
            max_model_len=8192,
            serve_args=K2_SERVE,
        ),
        ModelSpec(
            "granite-4.1-3b-base",
            "ibm-granite/granite-4.1-3b-base",
            "completions",
            {"temperature": 0.0},
            max_model_len=BASE_CONTEXT,
        ),
        ModelSpec(
            # Thinking is on by default in the chat template ("full thinking").
            "granite-4.2-3b",
            "ibm-granite/granite-4.2-3b",
            "chat",
            {"temperature": 1.0, "top_p": 0.95},
            serve_args=["--reasoning-parser", "granite_thinking_parser"],
        ),
        ModelSpec(
            "qwen3.5-9b",
            "Qwen/Qwen3.5-9B",
            "chat",
            QWEN35_THINKING,
            serve_args=QWEN35_SERVE,
            num_gpus=2,
        ),
        ModelSpec(
            "qwen3.5-4b",
            "Qwen/Qwen3.5-4B",
            "chat",
            QWEN35_THINKING,
            serve_args=QWEN35_SERVE,
        ),
        # The smallest Qwen thinks the longest (often 60-100K tokens on AIME) and
        # long-context decoding is slow, so it gets the most GPUs.
        ModelSpec(
            "qwen3.5-2b",
            "Qwen/Qwen3.5-2B",
            "chat",
            QWEN35_THINKING,
            serve_args=QWEN35_SERVE,
            num_gpus=3,
        ),
        ModelSpec(
            "llama-3.2-3b-base",
            "meta-llama/Llama-3.2-3B",
            "completions",
            {"temperature": 0.6, "top_p": 0.9},
            max_model_len=BASE_CONTEXT,
            gated=True,
        ),
        ModelSpec(
            # No reasoning phase: answers are ~1K tokens, and the samples that do
            # not stop are repetition loops, so the large window buys nothing.
            "llama-3.2-3b-instruct",
            "meta-llama/Llama-3.2-3B-Instruct",
            "chat",
            {"temperature": 0.6, "top_p": 0.9},
            max_model_len=BASE_CONTEXT,
            gated=True,
        ),
    ]
}
