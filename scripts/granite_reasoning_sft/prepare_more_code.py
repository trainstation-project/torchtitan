# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""LiveCodeBench-format selections from further code trace datasets.

    PYTHONPATH=<repo root> python prepare_more_code.py collect <name>
    <eval python> verify_more_code.py <name>
    PYTHONPATH=<repo root> python prepare_more_code.py finalize <name>
    -> data_code_<name>_aligned_v2/train-000NN.parquet, heldout.parquet, stats.json

Sources (partial downloads, see download_more.py):
  cf        open-r1/codeforces-cots, solutions_py_decontaminated (DeepSeek-R1). Not filtered for
            correctness upstream; tests = the problem's public, private and generated tests.
  pt_code   nvidia/Nemotron-Post-Training-Dataset-v1, code split (DeepSeek-R1-0528). The prompt is
            not in the dataset ("-"); question and tests are joined from BAAI/TACO by (split, index).
  ot3_code  open-thoughts/OpenThoughts3-1.2M, nvidia/OpenCodeReasoning rows (QwQ-32B). Tests are
            joined from BAAI/TACO by question text.
  am_code   a-m-team/AM-Thinking-v1-Distilled, code.jsonl (AM-Thinking-v1), stdin rows with the
            dataset's own tests.
  sr_code    Alibaba-Apsara/Superior-Reasoning-SFT-gpt-oss-120b, code rows (gpt-oss-120b). Tests are joined
            from BAAI/TACO by question text; rows whose problem is not in TACO are dropped.
  rstar_syn  microsoft/rStar-Coder, synthetic_sft (QwQ-32B). No tests in this subset: every program is run on
            the worked examples of its problem statement.
  rstar_seed microsoft/rStar-Coder, seed_sft (QwQ-32B), rows with is_passed. Run on BAAI/TACO tests where
            the problem is in TACO; the other rows are kept on the upstream verdict (status upstream_passed).

collect keeps a trace when: the reasoning is non-empty, the final answer has exactly one python
block (the eval reads the last block; text around it is dropped, as in the other code sets), the
code runs in the eval sandbox (standard library only), the trace does not loop, neither reasoning
nor code quotes instructions of the source prompt, the question does not overlap a LiveCodeBench
problem (8-gram containment >= 0.3), and the row has at most 32768 tokens in the eval's chat
format. verify_more_code.py then runs every stdin program on up to 12 tests in the eval sandbox.
finalize keeps the rows that passed (and, for pt_code, class Solution answers to TACO starter-code
problems, which TACO cannot test), at most two per problem (the shortest), one percent of the
problems in heldout.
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
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "analysis"))
import code_features  # noqa: E402
import paths  # noqa: E402
from clean_code import sandbox_ok, starter_ok  # noqa: E402
from code_features import lcb_messages, shingles  # noqa: E402

HUB = paths.HUB
PARTIAL = paths.PARTIAL
TACO = HUB + "/datasets--BAAI--TACO/snapshots/*/ALL/"
RAW = paths.RAW
MAX_TOKENS = 32768
MAX_CHARS = 140_000
MAX_PER_PROBLEM = int(os.environ.get("MAX_PER_PROBLEM", 2))
HELDOUT_MOD = 100
NUM_SHARDS = 8
ROW_GROUP_SIZE = 500
MAX_TESTS = 12
MAX_TEST_CHARS = 2_000_000

_word = re.compile(r"[a-z0-9]+")
_block = re.compile(r"```python\n(.*?)\n```", re.S)
# Instructions of the source prompts; a trace that repeats them refers to text our prompt does not have.
ECHO = re.compile(
    r"Please use python programming language only|You must use ```python|final solution code block|"
    r"You will be given a competitive programming problem|Analyze the maximum input constraints|"
    r"Your solution must read input from standard input|Put your final solution within a single code block|"
    r"Do not include any debug prints|thoroughly optimized for both speed and memory|"
    r"Generate an executable Python function|simply call the function after the definition|"
    r"Return your final response|output the final answer within|<answer>|</answer>|"
    r"the user (?:says|said|asks|asked|wants|instruct)|the instruction (?:says|said|is)|as an AI|the system prompt",
    re.I,
)


def norm(text):
    return " ".join(_word.findall(text.lower()))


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
    text = text.strip()
    if not text.startswith("<think>") or text.count("</think>") != 1:
        return None
    think, answer = text[len("<think>") :].split("</think>")
    return think.strip(), answer.strip()


_taco = None


def taco():
    """{(split, index): (question, starter_code)} and {normalized question: (split, index)}."""
    global _taco
    if _taco is None:
        by_key, by_text = {}, {}
        for split in ("train", "test"):
            base = 0
            for path in sorted(glob.glob(f"{TACO}{split}-*.parquet")):
                for i, r in enumerate(
                    pq.read_table(
                        path, columns=["question", "starter_code"]
                    ).to_pylist()
                ):
                    by_key[(split, base + i)] = (r["question"], r["starter_code"] or "")
                    by_text.setdefault(norm(r["question"]), (split, base + i))
                base += i + 1
        _taco = (by_key, by_text)
    return _taco


# ---- adapters: file -> iterator of dicts (uuid, question, think, answer, source, problem, tests, test_key, starter)
def cf(path):
    cols = [
        "id",
        "prompt",
        "generation",
        "finish_reason",
        "problem_type",
        "interaction_format",
        "public_tests",
        "private_tests",
        "generated_tests",
    ]
    for r in pq.read_table(path, columns=cols).to_pylist():
        if (
            r["finish_reason"] != "stop"
            or r["problem_type"] != "diff"
            or r["interaction_format"]
        ):
            continue
        parts = split_think(r["generation"])
        if not parts or "# Problem\n\n" not in r["prompt"]:
            continue
        ins, outs = [], []
        for k in ("public_tests", "private_tests", "generated_tests"):
            t = r[k] or {}
            ins += t.get("input") or []
            outs += t.get("output") or []
        yield {
            "uuid": f"cf-{r['id']}",
            "question": r["prompt"].split("# Problem\n\n", 1)[1],
            "think": parts[0],
            "answer": parts[1],
            "source": "codeforces",
            "problem": f"cf-{r['id']}",
            "tests": {"inputs": ins, "outputs": outs},
            "test_key": "",
            "starter": "",
        }


def pt_code(path):
    by_key, _ = taco()
    for r in pq.read_table(
        path, columns=["uuid", "messages", "metadata", "reasoning"]
    ).to_pylist():
        meta = json.loads(r["metadata"] or "{}")
        if (
            r["reasoning"] != "on"
            or len(r["messages"]) != 2
            or meta.get("dataset") != "taco"
        ):
            continue
        key = (meta.get("split"), int(meta["index"]))
        parts = split_think(r["messages"][1]["content"])
        if not parts or key not in by_key:
            continue
        question, starter = by_key[key]
        yield {
            "uuid": r["uuid"],
            "question": question,
            "think": parts[0],
            "answer": parts[1],
            "source": f"taco/{meta.get('source')}",
            "problem": f"taco/{key[0]}/{key[1]}",
            "tests": None,
            "test_key": f"taco/{key[0]}/{key[1]}",
            "starter": starter,
        }


def ot3_code(path):
    by_key, by_text = taco()
    for i, r in enumerate(pq.read_table(path).to_pylist()):
        if (
            r["domain"] != "code"
            or r["source"] != "nvidia/OpenCodeReasoning"
            or len(r["conversations"]) != 2
        ):
            continue
        question = r["conversations"][0]["value"]
        key = by_text.get(norm(question))
        parts = split_think(r["conversations"][1]["value"])
        if not parts or key is None or by_key[key][1]:
            continue
        yield {
            "uuid": f"ot3-{os.path.basename(path)[6:11]}-{i}",
            "question": question,
            "think": parts[0],
            "answer": parts[1],
            "source": "OpenCodeReasoning",
            "problem": f"taco/{key[0]}/{key[1]}",
            "tests": None,
            "test_key": f"taco/{key[0]}/{key[1]}",
            "starter": "",
        }


_answer_tag = re.compile(r"<answer>(.*)</answer>", re.S)


def am_code(path):
    for i, r in enumerate(jsonl_part(path)):
        conv = r["conversations"]
        if len(conv) != 2:
            continue
        info, out_info = conv[0].get("info") or {}, conv[1].get("info") or {}
        if (
            out_info.get("verify_score") != 1.0
            or not info.get("test_case")
            or info.get("instruction_constrain")
        ):
            continue
        # One source is LiveCodeBench itself.
        if "live" in str(info.get("source", "")).lower():
            continue
        try:
            case = json.loads(info["test_case"])
        except ValueError:
            continue
        if case.get("call_type") != "std" or case.get("fn_name"):
            continue
        text = conv[1]["value"].strip()
        m = _answer_tag.search(text)
        if not text.startswith("<think>") or text.count("</think>") != 1 or not m:
            continue
        question = conv[0]["value"]
        h = zlib.crc32(norm(question).encode())
        yield {
            "uuid": f"am-{h:08x}-{zlib.crc32(text.encode()):08x}",
            "question": question,
            "think": text[len("<think>") :].split("</think>")[0].strip(),
            "answer": m.group(1).strip(),
            "source": f"am/{info.get('source')}",
            "problem": f"am-{h:08x}",
            "tests": {
                "inputs": case.get("inputs") or [],
                "outputs": case.get("outputs") or [],
            },
            "test_key": "",
            "starter": "",
        }


_example = re.compile(
    r"\**Input\**\s*:\**[ \t]*(.*?)\**Output\**\s*:\**[ \t]*(.*?)"
    r"(?=\n[ \t]*\**Input\**\s*:|\n[ \t]*[#*]*\s*(?:Explanation|Note|Constraints|Example)|\Z)",
    re.S,
)


def statement_examples(question):
    """(inputs, outputs) of the worked examples in a problem statement, [] when none can be read."""
    i = question.rfind("Examples")
    if i < 0:
        i = question.find("Example")
    if i < 0:
        return [], []

    def clean(x):
        x = re.sub(r"^```\w*[ \t]*\n?|\n?```$", "", x.strip()).strip("\n")
        return "\n".join(l.rstrip() for l in x.split("\n")) + "\n"

    ins, outs = [], []
    for a, b in _example.findall(question[i:])[:4]:
        a, b = clean(a), clean(b)
        if a.strip() and b.strip() and "```" not in a + b:
            ins.append(a)
            outs.append(b)
    return ins, outs


RSTAR = HUB + "/datasets--microsoft--rStar-Coder/snapshots/*/"


def rstar_syn(path):
    """Synthetic problems (QwQ-32B traces). No tests in the SFT subset: the examples of the statement are the tests."""
    pf = pq.ParquetFile(path)
    for g in range(pf.metadata.num_row_groups):
        for r in pf.read_row_group(
            g, columns=["question", "response", "seed_source"]
        ).to_pylist():
            if r["response"].count("</think>") != 1:
                continue
            think, answer = r["response"].split("</think>")
            ins, outs = statement_examples(r["question"])
            h = zlib.crc32(norm(r["question"]).encode())
            yield {
                "uuid": f"rss-{h:08x}-{zlib.crc32(r['response'].encode()):08x}",
                "question": r["question"],
                "think": think.strip(),
                "answer": answer.strip(),
                "source": f"rstar_syn/{r['seed_source']}",
                "problem": f"rss-{h:08x}",
                "tests": {"inputs": ins, "outputs": outs},
                "test_key": "",
                "starter": "",
            }


def rstar_seed(path):
    """Human-written problems (QwQ-32B traces), rows that passed the dataset's tests. Tests for our own run are
    joined from BAAI/TACO by question text where the problem is in TACO; the other rows keep the upstream verdict."""
    _, by_text = taco()
    pf = pq.ParquetFile(path)
    cols = ["question_id", "question", "starter_code", "response", "is_passed"]
    for g in range(pf.metadata.num_row_groups):
        for r in pf.read_row_group(g, columns=cols).to_pylist():
            starter = (r["starter_code"] or "").rstrip()
            if (
                not r["is_passed"]
                or r["response"].count("</think>") != 1
                or (starter and "class Solution" not in starter)
            ):
                continue
            think, answer = r["response"].split("</think>")
            key = by_text.get(norm(r["question"]))
            yield {
                "uuid": f"rsd-{r['question_id']}-{zlib.crc32(r['response'].encode()):08x}",
                "question": r["question"],
                "think": think.strip(),
                "answer": answer.strip(),
                "source": "rstar_seed",
                "problem": f"rsd-{r['question_id']}",
                "tests": None,
                "test_key": f"taco/{key[0]}/{key[1]}" if key and not starter else "",
                "starter": starter,
                "upstream": True,
                "own_starter": bool(starter),
            }


SR_CODE_PREFIX = "Here is a problem for which you need to generate an executable code in python programming language.\n\n"


def sr_code(path):
    """Superior-Reasoning-SFT-gpt-oss-120b, code rows. No tests in the dataset: joined from BAAI/TACO by question text."""
    by_key, by_text = taco()
    for r in jsonl_part(path):
        if r.get("domain") != "code" or not r["input"].startswith(SR_CODE_PREFIX):
            continue
        question = r["input"][len(SR_CODE_PREFIX) :]
        key = by_text.get(norm(question))
        parts = split_think(r["output"])
        if not parts or key is None or by_key[key][1]:
            continue
        yield {
            "uuid": f"sr-{r['uuid']}",
            "question": question,
            "think": parts[0],
            "answer": parts[1],
            "source": "superior_reasoning",
            "problem": f"taco/{key[0]}/{key[1]}",
            "tests": None,
            "test_key": f"taco/{key[0]}/{key[1]}",
            "starter": "",
        }


ADAPTERS = {
    "sr_code": (sr_code, PARTIAL + "/superior/*stage2*.part"),
    "rstar_syn": (rstar_syn, RSTAR + "synthetic_sft/*.parquet"),
    "rstar_seed": (rstar_seed, RSTAR + "seed_sft/*.parquet"),
    "cf": (
        cf,
        HUB
        + "/datasets--open-r1--codeforces-cots/snapshots/*/solutions_py_decontaminated/*.parquet",
    ),
    "pt_code": (
        pt_code,
        HUB
        + "/datasets--nvidia--Nemotron-Post-Training-Dataset-v1/snapshots/*/data/code-*.parquet",
    ),
    # same candidates and verdicts as pt_code (data_raw/code_pt_code_k4 links to data_raw/code_pt_code);
    # only finalize is run, with MAX_PER_PROBLEM=4
    "pt_code_k4": (
        pt_code,
        HUB
        + "/datasets--nvidia--Nemotron-Post-Training-Dataset-v1/snapshots/*/data/code-*.parquet",
    ),
    "ot3_code": (
        ot3_code,
        HUB + "/datasets--open-thoughts--OpenThoughts3-1.2M/snapshots/*/data/*.parquet",
    ),
    "am_code": (am_code, PARTIAL + "/am_thinking_full/code.jsonl.*.part"),
}


def n_tokens(messages):
    tok = code_features._tok
    return len(
        tok.encode(
            tok.apply_chat_template(messages).rstrip("\n"), add_bos=True, add_eos=False
        )
    )


def collect_file(task):
    name, path = task
    code_features._init()
    lcb = code_features._lcb
    counts, rows = {}, []

    def count(key):
        counts[key] = counts.get(key, 0) + 1

    for r in ADAPTERS[name][0](path):
        count("traces")
        think, answer = r["think"], r["answer"]
        if not think or "<think>" in think + answer or "</think>" in think + answer:
            count("drop_format")
            continue
        blocks = _block.findall(answer)
        if len(blocks) != 1:
            count("drop_not_one_python_block")
            continue
        code = blocks[0].strip("\n")
        if len(think) + len(code) + len(r["question"]) > MAX_CHARS:
            count("drop_too_long")
            continue
        stdin = any(k in code for k in ("input(", "sys.stdin", "open(0"))
        if r["starter"]:
            # Starter-code problem: the starter in the prompt is set by verify_more_code.py.
            if (
                stdin
                or "class Solution" not in r["starter"]
                or "class Solution" not in code
            ):
                count("drop_starter_problem_not_class_solution")
                continue
        elif not stdin:
            count("drop_does_not_read_stdin")
            continue
        if not sandbox_ok(code):
            count("drop_not_runnable_in_sandbox")
            continue
        if ECHO.search(think) or ECHO.search(code):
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
        question = r["question"].strip()
        qs = shingles(question)
        if (
            qs
            and max(
                (len(qs & s) / min(len(qs), len(s)) for _, s in lcb if s), default=0.0
            )
            >= 0.3
        ):
            count("drop_lcb_overlap")
            continue
        tests = ""
        if r["tests"] is not None:
            pairs = [
                (i, o)
                for i, o in zip(r["tests"]["inputs"], r["tests"]["outputs"])
                if isinstance(i, str)
                and isinstance(o, str)
                and len(i) + len(o) <= MAX_TEST_CHARS
            ]
            if not pairs:
                count("drop_no_tests")
                continue
            pairs = sorted(
                pairs, key=lambda p: zlib.crc32((p[0] + "\0" + p[1]).encode())
            )[:MAX_TESTS]
            tests = json.dumps(
                {"inputs": [p[0] for p in pairs], "outputs": [p[1] for p in pairs]}
            )
        messages = lcb_messages(question, think, f"```python\n{code}\n```", "")
        n = n_tokens(messages)
        if n > MAX_TOKENS:
            count("drop_too_long")
            continue
        count("candidates")
        rows.append(
            {
                "uuid": r["uuid"],
                "problem": question,
                "expected_answer": "",
                "source": r["source"],
                "messages": messages,
                "n_tokens": n,
                "problem_key": r["problem"],
                "tests": tests,
                "test_key": r["test_key"],
                "style": "class" if r["starter"] else "stdin",
                "upstream": bool(r.get("upstream")),
                "starter": r["starter"] if r.get("own_starter") else "",
            }
        )
    return rows, counts


def collect(name):
    files = sorted(glob.glob(ADAPTERS[name][1]))
    rows, counts = [], {"files": len(files)}
    with ProcessPoolExecutor(min(48, len(files))) as ex:
        for part, c in ex.map(collect_file, [(name, f) for f in files]):
            rows += part
            for k, v in c.items():
                counts[k] = counts.get(k, 0) + v
    rows = list({r["uuid"]: r for r in rows}.values())  # byte-range parts can overlap
    counts["candidates_unique"] = len(rows)
    out = f"{RAW}/code_{name}"
    os.makedirs(out, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(rows),
        f"{out}/candidates.parquet",
        row_group_size=ROW_GROUP_SIZE,
    )
    with open(f"{out}/collect_stats.json", "w") as f:
        json.dump(counts, f, indent=2)
    print(json.dumps(counts))


def finalize(name):
    code_features._init()
    raw = f"{RAW}/code_{name}"
    verdict = {r["uuid"]: r for r in pq.read_table(f"{raw}/verify.parquet").to_pylist()}
    counts, rows = {}, []
    for r in pq.read_table(f"{raw}/candidates.parquet").to_pylist():
        v = verdict[r["uuid"]]
        counts[v["status"]] = counts.get(v["status"], 0) + 1
        if v["status"] == "class_untested":
            if not starter_ok(v["starter"]):
                counts["drop_bad_starter"] = counts.get("drop_bad_starter", 0) + 1
                continue
            asst = r["messages"][-1]
            r["messages"] = lcb_messages(
                r["problem"], asst["reasoning_content"], asst["content"], v["starter"]
            )
            r["n_tokens"] = n_tokens(r["messages"])
            if r["n_tokens"] > MAX_TOKENS:
                continue
        elif v["status"] not in ("passed", "upstream_passed"):
            continue
        asst = r["messages"][-1]
        if ECHO.search(asst["reasoning_content"]) or ECHO.search(asst["content"]):
            counts["drop_quotes_source_prompt"] = (
                counts.get("drop_quotes_source_prompt", 0) + 1
            )
            continue
        rows.append(r)
    by_problem = {}
    for r in rows:
        by_problem.setdefault(r["problem_key"], []).append(r)
    train, heldout = [], []
    for key, group in by_problem.items():
        group = sorted(group, key=lambda x: (x["n_tokens"], x["uuid"]))[
            :MAX_PER_PROBLEM
        ]
        (heldout if zlib.crc32(key.encode()) % HELDOUT_MOD == 0 else train).extend(
            group
        )
    stats = {
        "collect": json.load(open(f"{raw}/collect_stats.json")),
        "verify": counts,
        "problems": len(by_problem),
    }
    for split, x in (("train", train), ("heldout", heldout)):
        stats[split] = {"rows": len(x), "tokens": sum(r["n_tokens"] for r in x)}
    for key in ("source", "style"):
        agg = {}
        for r in train:
            a = agg.setdefault(r[key], {"rows": 0, "tokens": 0})
            a["rows"] += 1
            a["tokens"] += r["n_tokens"]
        stats[f"train_by_{key}"] = dict(sorted(agg.items()))
    cols = ["uuid", "problem", "expected_answer", "source", "messages", "n_tokens"]
    strip = lambda x: [{k: r[k] for k in cols} for r in x]
    out = f"{paths.WORK}/data_code_{name}_aligned_v2"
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
    print(json.dumps({k: v for k, v in stats.items() if k != "collect"}))


if __name__ == "__main__":
    {"collect": collect, "finalize": finalize}[sys.argv[1]](sys.argv[2])
