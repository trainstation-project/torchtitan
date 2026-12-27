# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""RULER on a Hugging Face export of a gpt_trainstation checkpoint.

Runs lm-eval's RULER tasks one (task, length) at a time on one GPU with
``transformers`` generation, writing one JSON per item so that several
processes (one per GPU, each given a share of the items with ``--shard``)
fill the same folder and a rerun skips what is done.

The prompt is prefilled in chunks: scaled-dot-product attention on ROCm
materializes the full attention matrix, which does not fit for a 32K prompt
in one pass but does for a 2K chunk against the cached keys.
"""

import argparse
import itertools
import json
import os

import torch

import lm_eval
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager

TASKS = [
    "niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1",
    "niah_multikey_2", "niah_multikey_3", "niah_multiquery", "niah_multivalue",
    "ruler_vt", "ruler_cwe", "ruler_fwe", "ruler_qa_squad", "ruler_qa_hotpot",
]  # fmt: skip


class ChunkedPrefillLM(HFLM):
    prefill_chunk = 2048

    def _model_generate(self, context, max_length, stop, **generation_kwargs):
        past = None
        prompt = context[:, :-1]
        with torch.no_grad():
            for start in range(0, prompt.shape[1], self.prefill_chunk):
                out = self.model(
                    input_ids=prompt[:, start : start + self.prefill_chunk],
                    past_key_values=past,
                    use_cache=True,
                )
                past = out.past_key_values
                del out
        generation_kwargs["past_key_values"] = past
        return super()._model_generate(context, max_length, stop, **generation_kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Hugging Face model folder")
    parser.add_argument("output_dir")
    parser.add_argument("--lengths", type=int, nargs="+",
                        default=[4096, 8192, 16384, 32768])
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    parser.add_argument("--prefill_chunk", type=int, default=2048,
                        help="tokens per prefill forward; lower it to save memory")
    parser.add_argument("--limit", type=int, default=100,
                        help="samples per task and length (RULER builds 500)")
    parser.add_argument("--shard", default="0/1", help="i/n: every n-th item from i")
    args = parser.parse_args()

    index, count = (int(x) for x in args.shard.split("/"))
    # Longest first, so the shards get a similar amount of work.
    items = sorted(itertools.product(args.lengths, args.tasks), reverse=True)
    items = items[index::count]
    os.makedirs(args.output_dir, exist_ok=True)

    lm = ChunkedPrefillLM(
        pretrained=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        batch_size=1,
        # Room for the longest prompt plus the generated tokens.
        max_length=max(args.lengths) + 512,
        add_bos_token=False,
    )
    lm.prefill_chunk = args.prefill_chunk
    # Some models ship a large default max_new_tokens that would override the
    # task's own generation length.
    lm.model.generation_config.max_new_tokens = None
    for length, task in items:
        path = os.path.join(args.output_dir, f"{task}.{length}.json")
        if os.path.exists(path):
            continue
        manager = TaskManager(
            metadata={"max_seq_lengths": [length], "tokenizer": args.model}
        )
        results = lm_eval.simple_evaluate(
            model=lm, tasks=[task], task_manager=manager, limit=args.limit,
            metadata={"max_seq_lengths": [length], "tokenizer": args.model},
            log_samples=False, bootstrap_iters=0,
        )
        score = results["results"][task][f"{length},none"]
        with open(path + ".tmp", "w") as f:
            json.dump({"task": task, "length": length, "limit": args.limit,
                       "score": score, "results": results["results"][task]}, f,
                      indent=2, default=str)
        os.replace(path + ".tmp", path)
        print(f"RULER {task} @ {length}: {score:.4f}", flush=True)


if __name__ == "__main__":
    main()
