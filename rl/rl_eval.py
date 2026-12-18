"""Run the reference eval (same prompt, sampling, grading, resume) on RL candidate problems.

    cd <eval dir> && .venv/bin/python /mnt/shared/shuo/rl/rl_eval.py run --benchmarks rl_math|rl_code ...

Registers two benchmarks next to the eval's own and hands over to the eval CLI. Problems come from
rl/math_order.jsonl and rl/code_order.jsonl (the candidate files in a fixed random order, so --limit N
is a random sample and a larger N later resumes the same run).
"""
import json
import sys

EVAL_DIR = "/mnt/shared/shuo/eval_pr/torchtitan-sft/post_train_eval/reasoning"
RL = "/mnt/shared/shuo/rl"
sys.path.insert(0, EVAL_DIR)

from benchmarks.aime import Aime, MATH_INSTRUCTION  # noqa: E402
from benchmarks.livecodebench import LiveCodeBench, lcb_messages  # noqa: E402
from eval import cli  # noqa: E402
from eval.benchmark import Problem, register  # noqa: E402


class RlMath(Aime):
    rows = (0, None)  # slice of math_order.jsonl

    def load(self):
        out = []
        lines = open(f"{RL}/math_order.jsonl").readlines()[self.rows[0] : self.rows[1]]
        for line in lines:
            r = json.loads(line)
            out.append(
                Problem(
                    problem_id=r["id"],
                    messages=[{"role": "user", "content": f"{r['question']}\n{MATH_INSTRUCTION}"}],
                    reference=r["answer"],
                    meta={"source": r["source"]},
                )
            )
        return out


class RlCode(LiveCodeBench):
    def load(self):
        out = []
        for line in open(f"{RL}/code_order.jsonl"):
            r = json.loads(line)
            out.append(
                Problem(
                    problem_id=r["id"],
                    messages=lcb_messages(r["question"], ""),
                    reference={"testtype": "stdin", "fn_name": None, "inputs": r["inputs"], "outputs": r["outputs"]},
                    meta={"platform": r["source"], "difficulty": "unknown", "contest_date": ""},
                )
            )
        return out


register(RlMath("rl_math", "", "RL math candidates", official_scores={}))


class RlMathB(RlMath):
    rows = (5000, 7000)  # extension, so that about 5,000 problems survive the filter


register(RlMathB("rl_math_b", "", "RL math candidates 5000..7000", official_scores={}))
register(RlCode("rl_code", "RL code candidates", start_date="", end_date=""))
# The OpenAI client allows 1000 connections by default; lift that so --concurrency decides.
import httpx2  # noqa: E402
import eval.generate as _gen  # noqa: E402

_AsyncOpenAI = _gen.AsyncOpenAI


def _unlimited_client(**kw):
    http = httpx2.AsyncClient(limits=httpx2.Limits(max_connections=None, max_keepalive_connections=None), timeout=kw.get("timeout"))
    return _AsyncOpenAI(http_client=http, **kw)


_gen.AsyncOpenAI = _unlimited_client


cli.main()
