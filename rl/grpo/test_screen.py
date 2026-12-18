"""Checks of screen.py without a server (the answers are made up).

    cd /mnt/shared/shuo/eval_pr/torchtitan-sft/post_train_eval/reasoning && \
        .venv/bin/python /mnt/shared/shuo/rl/grpo/test_screen.py
"""
import argparse
import asyncio
import json
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import screen as S  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def args_for(tmp, name, **over):
    a = argparse.Namespace(
        list=os.path.join(tmp, "problems.jsonl"), out=os.path.join(tmp, name), model="m", base_url="x", tag="T",
        rounds=S.ROUNDS, max_rate=S.MAX_RATE, temperature=1.0, top_p=1.0, concurrency=64, request_timeout=10,
        max_error_share=0.01, min_answers_for_abort=400, report_every=1e9, seed_step=900_000,
    )
    for k, v in over.items():
        setattr(a, k, v)
    return a


def fake_rollout_maker(calls, fail=None):
    """Problem i is right with probability rate(i) and cut with probability cut(i); the outcome depends
    on the seed only, as with the server."""
    async def fake(client, sem, args, problem, seed, want_logprobs=False):
        async with sem:
            await asyncio.sleep(0)
        calls.append((problem["id"], seed))
        if fail and fail(problem, seed):
            return {"error": "made up"}
        rng = random.Random(seed)
        i = int(problem["id"][1:])
        rate = (1.0, 0.97, 0.9, 0.7, 0.5, 0.2, 0.0)[i % 7]
        cut = (0.0, 0.2, 0.6)[i % 3]
        if rng.random() < cut:
            return {"ids": [1] * 50, "finish": "length", "reward": 0}
        return {"ids": [1] * (10 + i % 5), "finish": "stop", "reward": int(rng.random() < rate)}
    return fake


def rows_of(out):
    return [json.loads(line) for line in open(os.path.join(out, "outcomes.jsonl"))]


# ---- the two rules ---------------------------------------------------------------------------------
s, c = "stop", "length"
check("after 4 answers: stop only if all 4 finished and are right",
      not S.go_on([1, 1, 1, 1], [s, s, s, s]) and S.go_on([1, 1, 1, 0], [s, s, s, s])
      and S.go_on([1, 1, 1, 0], [s, s, s, c]) and S.go_on([0, 0, 0, 0], [s, s, s, s]) and S.go_on([0, 0, 0, 0], [c, c, c, c]))
check("after 8 answers: go on only if a finished answer is wrong",
      S.go_on([1] * 7 + [0], [s] * 8) and not S.go_on([1] * 7 + [0], [s] * 7 + [c]) and not S.go_on([1] * 8, [s] * 8)
      and S.go_on([0] * 8, [s] * 8) and not S.go_on([0] * 8, [c] * 8))
r16 = lambda right, wrong, cut: ([1] * right + [0] * (wrong + cut), [s] * (right + wrong) + [c] * cut)  # noqa: E731
check("hard-pool rule: 16 answers, right at least once, right in at most the given share of the finished answers",
      S.is_hard(*r16(12, 4, 0), max_rate=0.8) and not S.is_hard(*r16(13, 3, 0), max_rate=0.8)
      and S.is_hard(*r16(11, 5, 0), max_rate=0.7) and not S.is_hard(*r16(12, 4, 0), max_rate=0.7)
      and S.is_hard(*r16(9, 7, 0), max_rate=0.6) and not S.is_hard(*r16(10, 6, 0), max_rate=0.6)
      and S.is_hard(*r16(1, 1, 14), max_rate=0.6) and not S.is_hard(*r16(2, 1, 13), max_rate=0.6)
      and S.is_hard(*r16(8, 8, 0), max_rate=0.5) and not S.is_hard(*r16(9, 7, 0), max_rate=0.5)
      and S.is_hard(*r16(9, 7, 0)) == (S.MAX_RATE >= 0.57) and S.is_hard(*r16(1, 15, 0))
      and not S.is_hard(*r16(0, 16, 0)) and not S.is_hard(*r16(0, 0, 16)) and not S.is_hard(*r16(9, 1, 6))
      and not S.is_hard([1, 0, 0, 0], [s] * 4) and not S.is_hard([1] * 7 + [0], [s] * 8)
      and not S.is_hard([1] * 8 + [0] * 7 + [None], [s] * 15 + ["error"]))

with tempfile.TemporaryDirectory() as tmp:
    problems = [{"id": f"p{i}", "question": "q", "answer": "1", "source": "s"} for i in range(700)]
    with open(os.path.join(tmp, "problems.jsonl"), "w") as f:
        for p in problems:
            f.write(json.dumps(p) + "\n")

    # ---- one clean pass ------------------------------------------------------------------------------
    calls = []
    a = args_for(tmp, "clean")
    rc = asyncio.run(S.main_async(a, rollout=fake_rollout_maker(calls), client=object()))
    rows = rows_of(a.out)
    by = {r["problem_id"]: r for r in rows}
    check("every problem has exactly one line and the pass reports success",
          rc == 0 and len(rows) == 700 and len(by) == 700 and all(len(r["rewards"]) == len(r["lengths"]) == len(r["finish"]) == r["answers"] for r in rows))
    ok = True
    for r in rows:
        n = r["answers"]
        ok &= n in (4, 8, 16)
        ok &= n == 4 or S.go_on(r["rewards"][:4], r["finish"][:4])
        ok &= n != 4 or not S.go_on(r["rewards"], r["finish"])
        ok &= n != 16 or S.go_on(r["rewards"][:8], r["finish"][:8])
        ok &= n != 8 or not S.go_on(r["rewards"], r["finish"])
    ended = {k: sum(r["answers"] == k for r in rows) for k in (4, 8, 16)}
    check("each problem stops exactly where the rules say", ok and min(ended.values()) > 0, f"ended after 4 / 8 / 16 answers: {ended}")
    seeds = {}
    for pid, seed in calls:
        seeds.setdefault(pid, []).append(seed)
    idx = {p["id"]: i for i, p in enumerate(problems)}
    check("answer j of problem i is asked once, with seed (seed_step * 1000003 + i) * 64 + j",
          len(calls) == sum(r["answers"] for r in rows) == len(set(calls))
          and all(sorted(v) == [(900_000 * 1_000_003 + idx[p]) * 64 + j for j in range(by[p]["answers"])] for p, v in seeds.items()),
          f"{len(calls)} requests")
    check("a cut answer is recorded as cut with reward 0 and counts neither as right nor as wrong",
          all(rw == 0 for r in rows for rw, fi in zip(r["rewards"], r["finish"]) if fi == "length")
          and any("length" in r["finish"] for r in rows)
          and S.tally([1, 0, 0, 1], ["stop", "length", "stop", "length"]) == (1, 1))
    hard = [r for r in rows if S.is_hard(r["rewards"], r["finish"], 0.8)]
    easy_kept = sum(1 for r in hard if int(r["problem_id"][1:]) % 7 == 0)
    never_right = sum(1 for r in hard if int(r["problem_id"][1:]) % 7 == 6)
    half = [r for r in rows if int(r["problem_id"][1:]) % 7 == 4 and int(r["problem_id"][1:]) % 3 == 0]
    check("problems that are always right or never right are not kept; most problems right half the time are (80% rule)",
          easy_kept == 0 and never_right == 0 and sum(S.is_hard(r["rewards"], r["finish"], 0.8) for r in half) >= 0.75 * len(half),
          f"{len(hard)} of 700 kept; of the {len(half)} right half the time and never cut: {sum(S.is_hard(r['rewards'], r['finish'], 0.8) for r in half)}")

    # ---- rerun: nothing is asked again -----------------------------------------------------------------
    calls2 = []
    rc = asyncio.run(S.main_async(a, rollout=fake_rollout_maker(calls2), client=object()))
    check("a rerun asks nothing and adds no line", rc == 0 and not calls2 and len(rows_of(a.out)) == 700)

    # ---- interrupted pass, then a rerun ------------------------------------------------------------------
    b = args_for(tmp, "resume")
    os.makedirs(b.out)
    with open(os.path.join(b.out, "outcomes.jsonl"), "w") as f:
        for r in rows[:300]:
            f.write(json.dumps(r) + "\n")
        f.write(json.dumps(rows[300])[:40])  # a line cut by a crash
        f.write("\n")
    calls3 = []
    rc = asyncio.run(S.main_async(b, rollout=fake_rollout_maker(calls3), client=object()))
    got = S.load_done(os.path.join(b.out, "outcomes.jsonl"))
    first300 = {r["problem_id"] for r in rows[:300]}
    check("after a crash only the missing problems are asked, and the results equal those of the clean pass",
          rc == 0 and len(got) == 700 and not any(pid in first300 for pid, _ in calls3)
          and all(got[p]["rewards"] == by[p]["rewards"] and got[p]["finish"] == by[p]["finish"] for p in by),
          f"{len({p for p, _ in calls3})} problems asked")

    # ---- a few failed requests: the problem is marked and asked again on the rerun --------------------------
    c_args = args_for(tmp, "errors")
    bad = {(900_000 * 1_000_003 + i) * 64 + 1 for i in (5, 50, 500)}
    calls4 = []
    rc = asyncio.run(S.main_async(c_args, rollout=fake_rollout_maker(calls4, fail=lambda p, seed: seed in bad), client=object()))
    rows4 = rows_of(c_args.out)
    failed = [r for r in rows4 if "error" in r["finish"]]
    check("a failed request marks its problem, the problem gets no further round and is never kept, and the pass reports it",
          rc == 3 and {r["problem_id"] for r in failed} == {"p5", "p50", "p500"} and all(r["answers"] == 4 for r in failed)
          and not any(S.is_hard(r["rewards"], r["finish"]) for r in failed))
    calls5 = []
    rc = asyncio.run(S.main_async(c_args, rollout=fake_rollout_maker(calls5), client=object()))
    got = S.load_done(os.path.join(c_args.out, "outcomes.jsonl"))
    check("the rerun asks exactly those problems again and the results equal those of the clean pass",
          rc == 0 and {p for p, _ in calls5} == {"p5", "p50", "p500"} and len(got) == 700
          and all(got[p]["rewards"] == by[p]["rewards"] for p in by))

    # ---- a server in trouble stops the pass -------------------------------------------------------------
    d = args_for(tmp, "broken")
    calls6 = []
    rc = asyncio.run(S.main_async(d, rollout=fake_rollout_maker(calls6, fail=lambda p, seed: seed % 5 == 0), client=object()))
    check("many failed requests stop the pass with an error code", rc == 2 and len(rows_of(d.out)) < 700,
          f"stopped after {len(rows_of(d.out))} problems")

print("\nALL PASSED" if not FAILED else f"\nFAILED: {FAILED}")
sys.exit(1 if FAILED else 0)
