"""Candidate pool of stdin/stdout code problems with tests for RL.

    HF_HOME=... <sft python> build_code.py  ->  rl/code_candidates.jsonl, rl/code_build_stats.json

Sources: nvidia/Nemotron-RL-coding-competitive_coding (data/*.parquet), guru-RL-v1.5 code (TACO-verified and
PrimeIntellect rows; the LeetCode and LiveCodeBench rows carry assert-style tests the eval grader cannot run
and are left out, the LiveCodeBench ones also because they are benchmark problems).
Filters, in order: statement 50..12000 chars; at least 3 usable tests (strings, <= 2 MB in all; at most 16 are
kept, chosen by hash); 8-gram overlap with a LiveCodeBench v6 eval problem < 0.15 (dropped rows are written
to code_dropped_leak.jsonl); not a question of the code SFT set; one row per normalized statement.
"""
import collections
import glob
import json
import zlib

import pyarrow.parquet as pq

import common

LEAK = 0.15
MAX_TESTS, MIN_TESTS, MAX_TEST_CHARS = 16, 3, 2_000_000
NV_MARK = "```python\n# Your code here\n```\n\n"
GURU_TAILS = [
    "\nRead the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the "
    "sample inputs). Enclose your code within ```python delimiters.",
    "\n\nThe input will be stdin and you should print your solution to stdout\n\n\nNow solve the problem and "
    "return the code.",
]
GURU_HEADS = [
    "Solve the programming task below in a Python markdown code block.\n",
    "Solve the following coding problem using the programming language python:\n\n",
]


def pick_tests(inputs, outputs):
    pairs = [(i, o) for i, o in zip(inputs, outputs) if isinstance(i, str) and isinstance(o, str)]
    pairs = sorted(pairs, key=lambda p: zlib.crc32((p[0] + "\0" + p[1]).encode()))
    out, size = [], 0
    for i, o in pairs:
        if len(out) == MAX_TESTS or size + len(i) + len(o) > MAX_TEST_CHARS:
            continue
        out.append((i, o))
        size += len(i) + len(o)
    return out


def sources():
    for f in sorted(glob.glob(f"{common.PROBE}/nvidia__Nemotron-RL-coding-competitive_coding/data/*.parquet")):
        pf = pq.ParquetFile(f)
        for g in range(pf.metadata.num_row_groups):
            for r in pf.read_row_group(g).to_pylist():
                text = r["responses_create_params"]["input"][-1]["content"]
                if NV_MARK not in text:
                    yield "nemotron_rl_cc/unparsed", None, [], []
                    continue
                t = r["verifier_metadata"]["unit_tests"]
                yield f"nemotron_rl_cc/{r['dataset']}/{r['source']}", text.split(NV_MARK, 1)[1], t["inputs"], t["outputs"]
    for name in ("taco", "primeintellect"):
        for f in glob.glob(f"{common.PROBE}/IFM__guru-RL-v1.5/code/train/codegen__{name}_*.parquet"):
            for r in pq.read_table(f, columns=["prompt", "reward_model"]).to_pylist():
                q = r["prompt"][-1]["content"]
                for h in GURU_HEADS:
                    if q.startswith(h):
                        q = q[len(h) :]
                for t in GURU_TAILS:
                    if q.endswith(t):
                        q = q[: -len(t)]
                try:
                    gt = json.loads(r["reward_model"]["ground_truth"])
                    ins, outs = gt.get("inputs") or [], gt.get("outputs") or []
                except (ValueError, AttributeError):
                    ins, outs = [], []
                if not isinstance(ins, list) or not isinstance(outs, list) or (isinstance(gt, dict) and gt.get("fn_name")):
                    ins, outs = [], []
                yield f"guru_v1.5/{name}", q, ins, outs


def main():
    index = common.EvalIndex(common.eval_problems(["lcb_v6"]))
    sft = set()
    for f in sorted(glob.glob(f"{common.SFT}/data_code_pool4_aligned_v2/*.parquet")):
        for p in pq.read_table(f, columns=["problem"]).column("problem").to_pylist():
            sft.add(common.norm_key(p))
    print("SFT code questions:", len(sft), flush=True)
    stats = collections.defaultdict(collections.Counter)
    seen, keep, leaks = set(), [], []
    for src, q, ins, outs in sources():
        st = stats[src.split("/")[0]]
        st["rows"] += 1
        q = (q or "").strip()
        if not (50 <= len(q) <= 12000):
            st["drop_length_or_unparsed"] += 1
            continue
        tests = pick_tests(ins, outs)
        if len(tests) < MIN_TESTS:
            st["drop_few_tests"] += 1
            continue
        ov, name = index.max_overlap(q)
        if ov >= LEAK:
            st["drop_eval_overlap"] += 1
            leaks.append({"source": src, "overlap": round(ov, 3), "eval": name, "question": q[:3000]})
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
        keep.append({"id": f"c{len(keep):06d}", "source": src, "question": q, "num_tests_upstream": len(ins),
                     "inputs": [t[0] for t in tests], "outputs": [t[1] for t in tests]})
    common.write_jsonl(f"{common.OUT}/code_candidates.jsonl", keep)
    common.write_jsonl(f"{common.OUT}/code_dropped_leak.jsonl", sorted(leaks, key=lambda r: -r["overlap"]))
    json.dump({k: dict(v) for k, v in stats.items()}, open(f"{common.OUT}/code_build_stats.json", "w"), indent=1)
    for k, v in stats.items():
        print(k, dict(v))
    print("kept", len(keep), "| leak-dropped", len(leaks))


main()
