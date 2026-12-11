# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Scorer parity: our scorer wrappers must agree with the official upstream command-line scorers.

We score the reference response files that ship with each upstream repo two ways -- (a) the official CLI
(`evaluation_main` for IFEval, `run_eval` for IFBench), run several times unseeded, and (b) pte.score -- and require:
  * every prompt on which the official runs agree with each other gets the identical per-instruction result from
    pte.score, and
  * the prompts on which official runs disagree are among the known upstream nondeterministic ones
    (pte.score.IFEVAL_NONDETERMINISTIC_KEYS for IFEval, none for IFBench).
CPU only.

    uv run python scripts/check_scorers.py
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import ifbench

from pte import benchmarks, score
from pte.benchmarks import VENDOR_DIR

NUM_OFFICIAL_RUNS = 5


def _official_cli(
    module: str, cwd: Path, input_data: Path, responses: Path
) -> dict[str, dict]:
    with tempfile.TemporaryDirectory() as out_dir:
        subprocess.run(
            [
                sys.executable,
                "-m",
                module,
                f"--input_data={input_data}",
                f"--input_response_data={responses}",
                f"--output_dir={out_dir}",
            ],
            cwd=cwd,
            check=True,
            capture_output=True,
        )
        result = {}
        for mode in ("strict", "loose"):
            # IFEval writes eval_results_<mode>.jsonl; IFBench prefixes the response file stem.
            (path,) = Path(out_dir).glob(f"*eval_results_{mode}.jsonl")
            for line in path.read_text().splitlines():
                r = json.loads(line)
                result.setdefault(r["prompt"], {})[mode] = (
                    r["follow_all_instructions"],
                    r["follow_instruction_list"],
                )
        return result


def _check_if(
    name: str,
    items,
    scorer,
    module: str,
    cwd: Path,
    input_data: Path,
    responses_file: Path,
    expected_nondet: set,
) -> bool:
    prompt_to_response = {}
    for line in responses_file.read_text().splitlines():
        r = json.loads(line)
        prompt_to_response[r["prompt"]] = r["response"]
    # A reference response file can predate an upstream prompt fix (IFEval key 2785 was
    # corrected on 2024-06-11, after the 2023-11 GPT-4 responses). The official CLI crashes on
    # such prompts, so both paths are compared on the prompts that have a response.
    excluded = [
        it.ref["key"]
        for it in items
        if it.messages[-1]["content"] not in prompt_to_response
    ]
    items = [it for it in items if it.messages[-1]["content"] in prompt_to_response]
    if excluded:
        print(
            f"        {name}: excluded keys whose prompt has no exact match in the reference response file: {excluded}"
        )
    ours = scorer(
        items, [prompt_to_response[it.messages[-1]["content"]] for it in items]
    )

    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for line in input_data.read_text().splitlines():
            if json.loads(line)["prompt"] in prompt_to_response:
                f.write(line + "\n")
        filtered_input = Path(f.name)
    runs = [
        _official_cli(module, cwd, filtered_input, responses_file)
        for _ in range(NUM_OFFICIAL_RUNS)
    ]
    filtered_input.unlink()

    nondet, mismatches = set(), []
    for it, o in zip(items, ours, strict=True):
        p = it.messages[-1]["content"]
        if any(run[p] != runs[0][p] for run in runs[1:]):
            nondet.add(it.ref["key"])
        if it.ref["key"] in expected_nondet or it.ref["key"] in nondet:
            continue  # no stable official reference to compare against
        ref = runs[0][p]
        if (bool(o["prompt_strict"]), o["inst_strict"]) != tuple(ref["strict"]) or (
            bool(o["prompt_loose"]),
            o["inst_loose"],
        ) != tuple(ref["loose"]):
            mismatches.append(it.ref["key"])

    n = len(items)
    agg = {
        "prompt_strict": sum(o["prompt_strict"] for o in ours) / n,
        "prompt_loose": sum(o["prompt_loose"] for o in ours) / n,
        "inst_strict": sum(sum(o["inst_strict"]) for o in ours)
        / sum(len(o["inst_strict"]) for o in ours),
        "inst_loose": sum(sum(o["inst_loose"]) for o in ours)
        / sum(len(o["inst_loose"]) for o in ours),
    }
    passed = not mismatches and nondet <= expected_nondet
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {n} prompts")
    print(
        f"        prompts where {NUM_OFFICIAL_RUNS} unseeded official runs disagree: {sorted(nondet)} "
        f"(allowed: known upstream nondeterministic {sorted(expected_nondet)})"
    )
    print(
        f"        per-prompt mismatches vs official on all other prompts: {len(mismatches)} {mismatches[:10]}"
    )
    print(
        "        aggregate (pte.score, seeded) on upstream reference responses: "
        + ", ".join(f"{k}={100 * v:.2f}" for k, v in agg.items())
    )
    return passed


def main() -> int:
    ife = VENDOR_DIR / "instruction_following_eval"
    ifb = VENDOR_DIR / "ifbench_eval"
    ok = _check_if(
        "IFEval (GPT-4 reference responses, google-research@e6890f85)",
        benchmarks.load("ifeval"),
        score.score_ifeval,
        "instruction_following_eval.evaluation_main",
        VENDOR_DIR,
        ife / "data" / "input_data.jsonl",
        ife / "data" / "input_response_data_gpt4_20231107_145030.jsonl",
        expected_nondet=set(score.IFEVAL_NONDETERMINISTIC_KEYS),
    )
    ok &= _check_if(
        "IFBench (sample_output.jsonl, allenai/IFBench@48891866)",
        benchmarks.load("ifbench"),
        score.score_ifbench,
        "run_eval",
        ifb,
        Path(ifbench.data_path()),
        ifb / "data" / "sample_output.jsonl",
        expected_nondet=set(),
    )
    print("scorer parity:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
