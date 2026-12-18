"""Screen pool problems with one policy: which problems does it get wrong often?

Every problem gets answers with the request, sampling parameters and grader of rollout.py (its
one_rollout is used unchanged), in rounds of 4, 8 and 16 answers in total. A problem stops early when
its answers so far show that it will not be one of the hard problems wanted:

  after 4 answers: stop if all 4 finished and are right
  after 8 answers: stop unless a finished answer is wrong

"Finished" = not cut at the context limit; a cut answer counts neither as right nor as wrong, as in the
rollouts with OVERLONG=exclude. One line per problem is appended to <out>/outcomes.jsonl (the fields of
rl/own_policy_outcomes.jsonl plus `answers`); a rerun skips the problems that are already there and
asks again for those with a failed request.

    cd /mnt/shared/shuo/eval_pr/torchtitan-sft/post_train_eval/reasoning && \
        .venv/bin/python /mnt/shared/shuo/rl/grpo/screen.py --list problems.jsonl --out DIR --model NAME
"""
import argparse
import asyncio
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rollout as R  # noqa: E402

ROUNDS = (4, 8, 16)
MAX_RATE = 0.6  # hard pool: right in at most this share of the finished answers


def tally(rewards, finish):
    """(right, wrong) among the finished answers."""
    done = [r for r, f in zip(rewards, finish) if f == "stop"]
    return sum(done), len(done) - sum(done)


def go_on(rewards, finish):
    """After a round: does the problem get the next round?"""
    right, wrong = tally(rewards, finish)
    if len(rewards) <= 4:
        return not (right == len(rewards) and wrong == 0)  # not "all finished and right"
    return wrong >= 1


def is_hard(rewards, finish, max_rate=MAX_RATE, min_answers=16):
    """The rule of the hard pool: all rounds done, right at least once, and right in at most
    `max_rate` of the finished answers."""
    if len(rewards) < min_answers or "error" in finish:
        return False
    right, wrong = tally(rewards, finish)
    return right >= 1 and right / (right + wrong) <= max_rate


async def screen_one(client, sem, args, problem, index, rollout):
    rewards, lengths, finish = [], [], []
    base = (args.seed_step * 1_000_003 + index) * 64
    for upto in args.rounds:
        res = await asyncio.gather(
            *(rollout(client, sem, args, problem, base + j) for j in range(len(rewards), upto))
        )
        for r in res:  # keep the outcome only; the token ids and the text are dropped here
            if "error" in r:
                rewards.append(None), lengths.append(None), finish.append("error")
            else:
                rewards.append(r["reward"]), lengths.append(len(r["ids"])), finish.append(r["finish"])
        if "error" in finish or not go_on(rewards, finish):
            break
    return {
        "run": args.tag,
        "rollout_dir": "screen",
        "problem_id": problem["id"],
        "source": problem.get("source"),
        "answers": len(rewards),
        "rewards": rewards,
        "lengths": lengths,
        "finish": finish,
    }


def load_done(path):
    """Problems with a complete line (no failed request); the last line of a problem counts."""
    rows = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:  # a line cut by a crash
                continue
            rows[r["problem_id"]] = r
    return {p: r for p, r in rows.items() if "error" not in r["finish"]}


async def main_async(args, rollout=None, client=None):
    rollout = rollout or R.one_rollout
    problems = [json.loads(line) for line in open(args.list)]
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "outcomes.jsonl")
    done = load_done(path)
    todo = [(i, p) for i, p in enumerate(problems) if p["id"] not in done]
    print(f"{R.now()} {len(problems)} problems, {len(done)} done before, {len(todo)} to screen", flush=True)
    sem = asyncio.Semaphore(args.concurrency)
    t0 = last = time.time()
    n = answers = errors = tokens = 0
    ended = {}
    own_client = client is None
    if own_client:
        limits = R.httpx2.Limits(max_connections=None, max_keepalive_connections=None)
        client = R.httpx2.AsyncClient(limits=limits, timeout=R.httpx2.Timeout(args.request_timeout))
    aborted = False
    try:
        tasks = [asyncio.ensure_future(screen_one(client, sem, args, p, i, rollout)) for i, p in todo]
        with open(path, "a") as f:
            for fut in asyncio.as_completed(tasks):
                row = await fut
                f.write(json.dumps(row) + "\n")
                f.flush()
                n += 1
                answers += row["answers"]
                errors += row["finish"].count("error")
                tokens += sum(x or 0 for x in row["lengths"])
                ended[row["answers"]] = ended.get(row["answers"], 0) + 1
                if answers >= args.min_answers_for_abort and errors > args.max_error_share * answers:
                    aborted = True
                    break
                if time.time() - last >= args.report_every or n == len(todo):
                    last = time.time()
                    dt = max(last - t0, 1e-9)
                    print(f"{R.now()} {n} of {len(todo)} problems, {answers} answers, {tokens / 1e6:.1f}M tokens, "
                          f"{tokens / dt / 1000:.1f}K tokens/s, {errors} failed requests, ended after "
                          + ", ".join(f"{k}: {v}" for k, v in sorted(ended.items())), flush=True)
        if aborted:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        if own_client:
            await client.aclose()
    if aborted:
        print(f"{R.now()} stopped: {errors} of {answers} requests failed; the server needs a look", flush=True)
        return 2
    rows = load_done(path)
    listed = [rows[p["id"]] for p in problems if p["id"] in rows]
    hard = sum(1 for r in listed if is_hard(r["rewards"], r["finish"], args.max_rate, args.rounds[-1]))
    print(f"{R.now()} done: {len(listed)} of {len(problems)} problems have outcomes, {hard} meet the hard-pool rule "
          f"(right at least once, right in at most {args.max_rate:.0%} of the finished answers); "
          f"this run: {answers} answers, {tokens / 1e6:.1f}M tokens, {time.time() - t0:.0f} s, {errors} failed requests",
          flush=True)
    return 0 if len(listed) == len(problems) else 3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", required=True, help="jsonl of problems (id, question, answer)")
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8200/v1")
    p.add_argument("--tag", default="SCREEN-mb3-step4800")
    p.add_argument("--rounds", type=lambda s: tuple(int(x) for x in s.split(",")), default=ROUNDS)
    p.add_argument("--max-rate", type=float, default=MAX_RATE)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--concurrency", type=int, default=2560)
    p.add_argument("--request-timeout", type=float, default=5400)
    p.add_argument("--max-error-share", type=float, default=0.01)
    p.add_argument("--min-answers-for-abort", type=int, default=400)
    p.add_argument("--report-every", type=float, default=120)
    p.add_argument("--seed-step", type=int, default=900_000, help="keeps the seeds apart from those of the rollouts")
    args = p.parse_args()
    sys.exit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
