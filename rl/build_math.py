"""Candidate pool of integer-answer math problems for RL.

    HF_HOME=... <sft python> build_math.py  ->  rl/math_candidates.jsonl, rl/math_build_stats.json

Sources (priority order for duplicates): Nemotron-Cascade-RL-Math, guru-RL-v1.5 math, Nemotron-RL-Math-v2
(rows that are not masked placeholders), Nemotron-RL-math-OpenMathReasoning.
Filters, in order: answer is a plain integer for the eval's AIME grader; question 30..3000 chars, no link or
image reference; 8-gram overlap with an AIME 2025/2026 problem < 0.15 (dropped rows are written to
math_dropped_leak.jsonl); not a question of the math SFT set; one row per normalized question.
"""
import collections
import glob
import json

import pyarrow.parquet as pq

import common

common.use_eval()
from benchmarks import aime  # noqa: E402

LEAK = 0.15
GURU_SUFFIX = " Please output the final answer within \\boxed{}."


def sources():
    for r in json.load(open(f"{common.PROBE}/nvidia__Nemotron-Cascade-RL-Math/math.json")):
        yield "cascade_rl_math/" + r["source"], r["problem"], r["answer"], {}
    for f in sorted(glob.glob(f"{common.PROBE}/IFM__guru-RL-v1.5/math/train/*.parquet")):
        cols = ["prompt", "reward_model", "data_source", "qwen2.5_7b_pass_rate", "qwen3_30b_pass_rate"]
        for r in pq.read_table(f, columns=cols).to_pylist():
            q = r["prompt"][-1]["content"]
            if q.endswith(GURU_SUFFIX):
                q = q[: -len(GURU_SUFFIX)]
            extra = {"qwen7b": r["qwen2.5_7b_pass_rate"], "qwen30b": r["qwen3_30b_pass_rate"]}
            yield "guru_v1.5/" + r["data_source"], q, r["reward_model"]["ground_truth"], extra
    for line in open(f"{common.PROBE}/nvidia__Nemotron-RL-Math-v2/data/train.jsonl"):
        r = json.loads(line)
        if not r.get("_hf_question_placeholder"):
            yield "nemotron_rl_math_v2", r["question"], r["expected_answer"], {}
    for line in open(f"{common.PROBE}/nvidia__Nemotron-RL-math-OpenMathReasoning/train.jsonl"):
        r = json.loads(line)
        yield "nemotron_rl_omr", r["question"], r["expected_answer"], {}


def main():
    index = common.EvalIndex(common.eval_problems(["aime25", "aime26"]))
    sft = set()
    for f in sorted(glob.glob(f"{common.SFT}/data_math_speciale_k4_v1/*.parquet")):
        for p in pq.read_table(f, columns=["problem"]).column("problem").to_pylist():
            sft.add(common.norm_key(p))
    print("SFT math questions:", len(sft), flush=True)
    stats = collections.defaultdict(collections.Counter)
    seen, keep, leaks = set(), [], []
    for src, q, a, extra in sources():
        top = src.split("/")[0]
        st = stats[top]
        st["rows"] += 1
        q = str(q or "").strip()
        value = aime.normalize_integer(str(a)) if a is not None else None
        if value is None:
            st["drop_not_integer"] += 1
            continue
        if not (30 <= len(q) <= 3000) or "http" in q or "![" in q or "<img" in q:
            st["drop_length_or_image"] += 1
            continue
        ov, name = index.max_overlap(q)
        if ov >= LEAK:
            st["drop_eval_overlap"] += 1
            leaks.append({"source": src, "overlap": round(ov, 3), "eval": name, "question": q, "answer": str(a)})
            continue
        key = common.norm_key(q)
        if key in sft:
            st["drop_in_sft"] += 1
            continue
        if key in seen:
            st["drop_duplicate"] += 1
            continue
        seen.add(key)
        st["kept"] += 1
        keep.append({"id": f"m{len(keep):06d}", "source": src, "question": q, "answer": str(value), **extra})
    common.write_jsonl(f"{common.OUT}/math_candidates.jsonl", keep)
    common.write_jsonl(f"{common.OUT}/math_dropped_leak.jsonl", sorted(leaks, key=lambda r: -r["overlap"]))
    json.dump({k: dict(v) for k, v in stats.items()}, open(f"{common.OUT}/math_build_stats.json", "w"), indent=1)
    for k, v in stats.items():
        print(k, dict(v))
    print("kept", len(keep), "| leak-dropped", len(leaks))


main()
