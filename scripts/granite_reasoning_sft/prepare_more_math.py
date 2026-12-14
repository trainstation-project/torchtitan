# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Raw AIME-style selections from further math trace datasets.

    PYTHONPATH=<repo root> python prepare_more_math.py <name>
    -> data_raw/math_<name>/train-000NN.parquet, heldout.parquet, stats.json

followed by the two passes every math set goes through:

    align_math.py data_raw/math_<name> data_math_<name>_aligned      (answer ends in one \\boxed{integer})
    clean_math.py data_math_<name>_aligned data_math_<name>_aligned_v2  (prompt = eval prompt, eval grader
                                                                      accepts the answer, source artefacts
                                                                      removed, exact token counts)

Sources (partial downloads, see download_more.py):
  pt_math    nvidia/Nemotron-Post-Training-Dataset-v1, math split (DeepSeek-R1-0528)
  math_v3    nvidia/Nemotron-SFT-Math-v3, rows without the Python tool (DeepSeek-V3.2-Speciale)
  am_math    a-m-team/AM-Thinking-v1-Distilled, math.jsonl (AM-Thinking-v1), rows with verify_score 1
  ot3_math   open-thoughts/OpenThoughts3-1.2M, math rows (QwQ-32B); no reference answers
  mathtrace  zhengyiyang2023/MathTrace (DeepSeek-V4-Flash); reference answers joined from OpenR1 by problem text
  math_v4    nvidia/Nemotron-SFT-Math-v4, rows without tools (DeepSeek-V4-Pro)
  sr_math    Alibaba-Apsara/Superior-Reasoning-SFT-gpt-oss-120b, math rows (gpt-oss-120b); no reference answers
  c2_math    nvidia/Nemotron-Cascade-2-SFT-Data math_notool (DeepSeek-V3.2 / V3.2-Speciale / GPT-OSS-120B);
             no reference answers; c2_speciale and c2_gptoss keep one generator

This stage keeps a trace when: the reference answer is an integer for the eval
grader, the trace has non-empty reasoning and a final answer with a \\boxed
value, the reasoning does not loop, neither reasoning nor answer quotes the
instructions of the source prompt (they are not in our prompt), the problem
does not overlap an AIME 2025/2026 problem (8-gram containment >= 0.5), and it
is short enough to possibly fit 32768 tokens. At most two traces per problem
(the shortest). One percent of the problems go to heldout.
"""
import glob
import json
import os
import re
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

HUB = paths.HUB
PARTIAL = paths.PARTIAL
OUT = paths.RAW
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
# more than any 32768-token row; the exact cut is made by clean_math.py (MAX_TOKENS). For 65536-token
# rows run with MAX_CHARS=260000.
MAX_CHARS = int(os.environ.get("MAX_CHARS", 130_000))
MAX_PER_PROBLEM = int(os.environ.get("MAX_PER_PROBLEM", 2))
HELDOUT_MOD = 100
NUM_SHARDS = 8
ROW_GROUP_SIZE = 500

paths.use_eval()
from benchmarks import aime as math_grader  # noqa: E402  (the eval's AIME grader)

_word = re.compile(r"[a-z0-9]+")
# Instructions of the source prompts; a trace that repeats them refers to text our prompt does not have.
ECHO = re.compile(
    r"\(and only answer\)|only answer inside|Solve the following math problem|put the answer inside|"
    r"output the final answer within|You will be given a problem|Return your final response|<answer>|</answer>|the user (?:says|said|asks|asked|wants|instruct)|the instruction (?:says|said|is)|"  # noqa: B950
    r"as an AI|the system prompt|Your task is to solve a given problem",
    re.I,
)
_aime = None


def shingles(text, n=8):
    w = _word.findall(text.lower())
    return {hash(" ".join(w[i : i + n])) for i in range(max(0, len(w) - n + 1))}


def aime():
    global _aime
    if _aime is None:
        _aime = [shingles(text) for text in paths.eval_problems("math").values()]
    return _aime


def jsonl_part(path):
    """Complete lines of a byte-range part (the first and the last line are cut)."""
    with open(path, "rb") as f:
        lines = f.read().split(b"\n")
    for line in lines[1:-1]:
        if line.strip():
            try:
                yield json.loads(line)
            except ValueError:
                continue


def split_think(text):
    """('reasoning', 'answer') of '<think>..</think>answer', or None."""
    text = text.strip()
    if not text.startswith("<think>") or text.count("</think>") != 1:
        return None
    think, answer = text[len("<think>") :].split("</think>")
    return think.strip(), answer.strip()


# ---- adapters: file -> iterator of (uuid, problem, reference, reasoning, answer, source)
def pt_math(path):
    for r in pq.read_table(
        path, columns=["uuid", "messages", "metadata", "reasoning"]
    ).to_pylist():
        meta = json.loads(r["metadata"] or "{}")
        if (
            r["reasoning"] != "on"
            or len(r["messages"]) != 2
            or "expected_answer" not in meta
        ):
            continue
        parts = split_think(r["messages"][1]["content"])
        if parts:
            yield r["uuid"], r["messages"][0]["content"], meta[
                "expected_answer"
            ], *parts, meta.get("problem_source", "")


def math_v3(path):
    for r in jsonl_part(path):
        if (
            r.get("tool_usage") != "without Python TIR"
            or r.get("changed_answer_to_majority")
            or len(r["messages"]) != 2
        ):
            continue
        a = r["messages"][1]
        yield r["uuid"], r["problem"], r["expected_answer"], (
            a.get("reasoning_content") or ""
        ).strip(), (a.get("content") or "").strip(), r.get("data_source", "")


_answer_tag = re.compile(r"<answer>(.*)</answer>", re.S)


def am_math(path):
    for i, r in enumerate(jsonl_part(path)):
        conv = r["conversations"]
        if len(conv) != 2:
            continue
        info = conv[0].get("info") or {}
        out_info = conv[1].get("info") or {}
        if out_info.get("verify_score") != 1.0 or not info.get("ground_truth"):
            continue
        text = conv[1]["value"].strip()
        m = _answer_tag.search(text)
        if not text.startswith("<think>") or text.count("</think>") != 1 or not m:
            continue
        think = text[len("<think>") :].split("</think>")[0].strip()
        uid = (
            f"{os.path.basename(path)}-{zlib.crc32(conv[0]['value'].encode()):08x}-{i}"
        )
        yield uid, conv[0]["value"], str(info["ground_truth"]), think, m.group(
            1
        ).strip(), info.get("source", "")


def ot3_math(path):
    for i, r in enumerate(pq.read_table(path).to_pylist()):
        if r["domain"] != "math" or len(r["conversations"]) != 2:
            continue
        parts = split_think(r["conversations"][1]["value"])
        if not parts:
            continue
        pred = math_grader.last_boxed(parts[1])
        if pred is None:
            continue
        # No reference answer in this dataset: the trace's own answer stands in (unverified).
        uid = f"{os.path.basename(path)[6:11]}-{i}"
        yield uid, r["conversations"][0]["value"], pred, *parts, r["source"]


_numina = None


def numina_answers():
    """Normalized problem text -> reference answer, from OpenR1-Math-220k (same NuminaMath-1.5 problems)."""
    global _numina
    if _numina is None:
        _numina = {}
        for f in glob.glob(
            HUB + "/datasets--open-r1--OpenR1-Math-220k/snapshots/*/all/*.parquet"
        ):
            t = pq.read_table(
                f, columns=["problem", "answer", "question_type"]
            ).to_pylist()
            for r in t:
                if r["question_type"] == "math-word-problem" and r["answer"]:
                    _numina[" ".join(_word.findall(r["problem"].lower()))] = r["answer"]
    return _numina


def mathtrace(path):
    ref = numina_answers()
    pf = pq.ParquetFile(path)
    for g in range(pf.metadata.num_row_groups):
        cols = ["id", "problem", "source", "is_completed", "reasoning", "final"]
        for r in pf.read_row_group(g, columns=cols).to_pylist():
            if not r["is_completed"] or not r["final"] or not r["reasoning"]:
                continue
            answer = ref.get(" ".join(_word.findall(r["problem"].lower())))
            if answer is None:
                continue
            yield r["id"], r["problem"], answer, r["reasoning"].strip(), r[
                "final"
            ].strip(), r["source"]


def math_v4(path):
    cols = [
        "uuid",
        "problem",
        "expected_answer",
        "messages",
        "tools",
        "source",
        "subset",
    ]
    pf = pq.ParquetFile(path)
    for g in range(pf.metadata.num_row_groups):
        for r in pf.read_row_group(g, columns=cols).to_pylist():
            if (
                r["tools"]
                or len(r["messages"]) != 2
                or r["messages"][1].get("tool_calls")
            ):
                continue
            a = r["messages"][1]
            yield r["uuid"], r["problem"], r["expected_answer"], (
                a.get("reasoning_content") or ""
            ).strip(), (a.get("content") or "").strip(), f"{r['source']}|{r['subset']}"


SR_SUFFIX = " Let's think step by step and output the final answer within \\boxed{}."


def sr_math(path):
    """Superior-Reasoning-SFT-gpt-oss-120b, math rows. No reference answers: the trace's own answer stands in."""
    for r in jsonl_part(path):
        if r.get("domain") != "math" or not r["input"].endswith(SR_SUFFIX):
            continue
        parts = split_think(r["output"])
        if not parts:
            continue
        pred = math_grader.last_boxed(parts[1])
        if pred is None:
            continue
        yield r["uuid"], r["input"][: -len(SR_SUFFIX)].strip(), pred, *parts, r[
            "meta"
        ].get("training_stage", "")


C2_PREFIX = (
    "Please reason step by step, and put your final answer within \\boxed{{}}.\n\n"
)


def c2_math(path, generator=None):
    """Nemotron-Cascade-2-SFT-Data math_notool. No reference answers: the trace's own answer stands in."""
    for r in jsonl_part(path):
        m = r["messages"]
        if (
            len(m) != 3
            or m[0]["role"] != "system"
            or not m[1]["content"].startswith(C2_PREFIX)
        ):
            continue
        if generator and r.get("generator") != generator:
            continue
        parts = split_think(m[2]["content"])
        if not parts:
            continue
        pred = math_grader.last_boxed(parts[1])
        if pred is None:
            continue
        problem = m[1]["content"][len(C2_PREFIX) :].strip()
        uid = f"c2-{zlib.crc32(problem.encode()):08x}-{zlib.crc32(m[2]['content'].encode()):08x}"
        yield uid, problem, pred, *parts, f"{r.get('source', '')}|{r.get('generator', '')}"


def c2_speciale(path):
    return c2_math(path, "DeepSeek-V3.2-Speciale")


def c2_gptoss(path):
    return c2_math(path, "GPT-OSS-120B")


ADAPTERS = {
    "math_v4": (
        math_v4,
        HUB + "/datasets--nvidia--Nemotron-SFT-Math-v4/snapshots/*/data/*.parquet",
    ),
    "math_v4_k8": (
        math_v4,
        HUB + "/datasets--nvidia--Nemotron-SFT-Math-v4/snapshots/*/data/*.parquet",
    ),  # MAX_PER_PROBLEM=8
    "sr_math": (sr_math, PARTIAL + "/superior/*.part"),
    "c2_math": (c2_math, PARTIAL + "/cascade2/math_notool.jsonl.*.part"),
    "c2_speciale": (c2_speciale, PARTIAL + "/cascade2/math_notool.jsonl.*.part"),
    "c2_full_k8": (
        c2_speciale,
        PARTIAL + "/cascade2_full/math_notool.jsonl.*.part",
    ),  # whole file, MAX_PER_PROBLEM=8
    "c2_gptoss": (c2_gptoss, PARTIAL + "/cascade2/math_notool.jsonl.*.part"),
    "mathtrace": (
        mathtrace,
        HUB + "/datasets--zhengyiyang2023--MathTrace/snapshots/*/*.parquet",
    ),
    "pt_math": (
        pt_math,
        HUB
        + "/datasets--nvidia--Nemotron-Post-Training-Dataset-v1/snapshots/*/data/math-*.parquet",
    ),
    "math_v3": (math_v3, PARTIAL + "/math_v3/*.part"),
    "math_v3_full": (
        math_v3,
        PARTIAL + "/math_v3_full/*.part",
    ),  # whole file, for the scaled-up run
    "math_v3_k8": (
        math_v3,
        PARTIAL + "/math_v3_full/*.part",
    ),  # same, run with MAX_PER_PROBLEM=8
    "math_v3_nonint": (
        math_v3,
        PARTIAL + "/math_v3/*.part",
    ),  # non-integer references (ALIGN_MODE=nonint downstream)
    "math_v3_full_nonint": (
        math_v3,
        PARTIAL + "/math_v3_full/*.part",
    ),  # same from the whole file
    "math_v3_k8_nonint": (
        math_v3,
        PARTIAL + "/math_v3_full/*.part",
    ),  # ALIGN_MODE=nonint MAX_PER_PROBLEM=8
    # the three k8 sets again with traces up to 65536 tokens: MAX_CHARS=260000 MAX_TOKENS=65536 MAX_PER_PROBLEM=8
    "c2_full_k8_64k": (
        c2_speciale,
        PARTIAL + "/cascade2_full/math_notool.jsonl.*.part",
    ),
    "math_v3_k8_64k": (math_v3, PARTIAL + "/math_v3_full/*.part"),
    "math_v3_k8_64k_nonint": (
        math_v3,
        PARTIAL + "/math_v3_full/*.part",
    ),  # also ALIGN_MODE=nonint
    "am_math": (am_math, PARTIAL + "/am_thinking_full/math.jsonl.*.part"),
    "ot3_math": (
        ot3_math,
        HUB + "/datasets--open-thoughts--OpenThoughts3-1.2M/snapshots/*/data/*.parquet",
    ),
}


def process(task):
    name, path = task
    counts, rows = {}, []

    def count(key):
        counts[key] = counts.get(key, 0) + 1

    for uid, problem, reference, think, answer, source in ADAPTERS[name][0](path):
        count("traces")
        if name.endswith("_nonint"):
            if math_grader.normalize_integer(str(reference)) is not None:
                count("drop_reference_is_integer")
                continue
        elif math_grader.normalize_integer(str(reference)) is None:
            count("drop_reference_not_integer")
            continue
        if (
            not think
            or not answer
            or "<think>" in think + answer
            or "</think>" in think + answer
        ):
            count("drop_format")
            continue
        if math_grader.last_boxed(answer) is None:
            count("drop_no_boxed")
            continue
        if len(think) + len(answer) + len(problem) > MAX_CHARS:
            count("drop_too_long")
            continue
        if ECHO.search(think) or ECHO.search(answer):
            count("drop_quotes_source_prompt")
            continue
        lines = {}
        for l in think.split("\n"):
            if len(l) > 20:
                lines[l] = lines.get(l, 0) + 1
        tail = think.encode()[-30000:]
        if (lines and max(lines.values()) >= 20) or len(zlib.compress(tail)) / max(
            1, len(tail)
        ) < 0.2:
            count("drop_looping")
            continue
        ps = shingles(problem)
        if (
            ps
            and max(
                (len(ps & s) / max(1, min(len(ps), len(s))) for s in aime()),
                default=0.0,
            )
            >= 0.5
        ):
            count("drop_aime_overlap")
            continue
        rows.append(
            {
                "uuid": uid,
                "problem": problem,
                "expected_answer": str(reference),
                "source": source,
                "messages": [
                    {
                        "role": "user",
                        "content": problem + SUFFIX,
                        "reasoning_content": "",
                    },
                    {
                        "role": "assistant",
                        "content": answer,
                        "reasoning_content": think,
                    },
                ],
                "n_tokens": 0,
                "chars": len(think) + len(answer),
            }
        )
    return rows, counts


def main():
    name = sys.argv[1]
    files = sorted(glob.glob(ADAPTERS[name][1]))
    rows, counts = [], {"files": len(files)}
    with ProcessPoolExecutor(min(48, len(files))) as ex:
        for part, c in ex.map(process, [(name, f) for f in files]):
            rows += part
            for k, v in c.items():
                counts[k] = counts.get(k, 0) + v
    rows = list({r["uuid"]: r for r in rows}.values())  # byte-range parts can overlap
    by_problem = {}
    for r in rows:
        by_problem.setdefault(
            zlib.crc32(" ".join(_word.findall(r["problem"].lower())).encode()), []
        ).append(r)
    train, heldout = [], []
    for h, group in by_problem.items():
        group = sorted(group, key=lambda x: (x["chars"], x["uuid"]))[:MAX_PER_PROBLEM]
        (heldout if h % HELDOUT_MOD == 0 else train).extend(group)
    stats = {
        "counts": counts,
        "problems": len(by_problem),
        "train": {"rows": len(train)},
        "heldout": {"rows": len(heldout)},
    }
    cols = ["uuid", "problem", "expected_answer", "source", "messages", "n_tokens"]
    strip = lambda x: [{k: r[k] for k in cols} for r in x]
    out = f"{OUT}/math_{name}"
    os.makedirs(out, exist_ok=True)
    for old in glob.glob(f"{out}/*.parquet"):
        os.remove(old)
    train.sort(key=lambda r: zlib.crc32(r["uuid"].encode()))
    per = -(-len(train) // NUM_SHARDS)
    for i in range(NUM_SHARDS):
        pq.write_table(
            pa.Table.from_pylist(strip(train[i * per : (i + 1) * per])),
            f"{out}/train-{i:05d}.parquet",
            row_group_size=ROW_GROUP_SIZE,
        )
    pq.write_table(
        pa.Table.from_pylist(strip(heldout)),
        f"{out}/heldout.parquet",
        row_group_size=ROW_GROUP_SIZE,
    )
    with open(f"{out}/stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
