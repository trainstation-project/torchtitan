# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Scoring with the official upstream scorers (fetched verbatim, see vendor/MANIFEST.json).

Each scorer takes the benchmark items and one response string per item and returns one
record per item with the official per-item metrics. Thinking-model responses must already
have the reasoning removed (vLLM's reasoning parser returns it separately); the scorers
only ever see the final answer text.
"""

from pte.benchmarks import Item

# Upstream IFEval checkers are not deterministic: `langdetect` is random unless seeded, and
# LetterFrequencyChecker replaces a non-alphabetic `letter` kwarg with
# random.choice(string.ascii_letters) (instructions.py, google-research@e6890f85), which hits
# IFEval keys 1122 ('#') and 1129 ('!'). We don't modify upstream code; we seed so scores are
# reproducible, and reports also give IFEval with these keys excluded.
IFEVAL_NONDETERMINISTIC_KEYS = (1122, 1129)
SCORER_SEED = 0


def _instruction_following(items: list[Item], responses: list[str], lib) -> list[dict]:
    import random

    import langdetect

    langdetect.DetectorFactory.seed = SCORER_SEED
    out = []
    for item, response in zip(items, responses, strict=True):
        random.seed(SCORER_SEED)
        inp = lib.InputExample(
            key=item.ref["key"],
            instruction_id_list=item.ref["instruction_id_list"],
            prompt=item.messages[-1]["content"],
            kwargs=[dict(k) for k in item.ref["kwargs"]],
        )
        prompt_to_response = {inp.prompt: response}
        strict = lib.test_instruction_following_strict(inp, prompt_to_response)
        loose = lib.test_instruction_following_loose(inp, prompt_to_response)
        out.append(
            {
                "prompt_strict": float(strict.follow_all_instructions),
                "prompt_loose": float(loose.follow_all_instructions),
                "inst_strict": strict.follow_instruction_list,
                "inst_loose": loose.follow_instruction_list,
            }
        )
    return out


def score_ifeval(items: list[Item], responses: list[str]) -> list[dict]:
    from instruction_following_eval import evaluation_lib

    return _instruction_following(items, responses, evaluation_lib)


def score_ifbench(items: list[Item], responses: list[str]) -> list[dict]:
    from ifbench_eval import evaluation_lib

    return _instruction_following(items, responses, evaluation_lib)
