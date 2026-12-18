"""Rollouts for one GRPO step, with dynamic sampling.

    cd <eval dir> && .venv/bin/python rollout.py --run-dir <dir> --step N --model <served name> ...

Draws problems from the pool (a fresh permutation per pass over the pool, cursor kept in
<run>/sampler.json), asks the served policy for --group-size answers per problem and grades them with
the eval's own AIME grader. Prompt, chat template and reasoning parser are the ones of the reference
eval; an answer that hit the context limit counts as wrong.

Dynamic sampling: groups whose answers are all right or all wrong carry no gradient and are left out.
Waves of groups are sampled until --min-frac of the target is informative; with more than --max-groups
informative groups a seeded random subset is trained on. With --min-frac 1 and --max-groups equal to
the target this is the dynamic sampling of DAPO (verl filter_groups: generate until the batch is full,
then cut it to the batch size): every step trains on exactly --target-groups groups, and a step that
is still short after --max-waves waves is rejected. A wave is sized from the share of informative
groups seen so far, with --wave-margin standard deviations of room so that one wave usually is enough.
Every started group is finished (no early cut), so which problems get trained on does not depend on
how long their answers are.

--overlong exclude: an answer that hit the context limit is not graded at all (the trainer leaves it
out of the loss and of the group statistics), so a group is informative when its finished answers are
neither all right nor all wrong. With --overlong wrong it counts as a wrong answer. With --overlong
baseline it counts as a wrong answer in the group's mean and std (so a group with some right answers
and the rest cut is informative), but the trainer takes no gradient through it.

Writes <run>/rollouts/step-N/{train_groups.jsonl, groups_all.jsonl, samples_text.jsonl, meta.json}
and then ROLLOUT_DONE.
"""
import argparse
import asyncio
import json
import math
import os
import random
import statistics
import sys
import time

import httpx2

EVAL_DIR = "/mnt/shared/shuo/eval_pr/torchtitan-sft/post_train_eval/reasoning"
sys.path.insert(0, EVAL_DIR)
from benchmarks.aime import MATH_INSTRUCTION, is_correct  # noqa: E402


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def wave_size(need, p, margin):
    """Groups to sample so that the informative ones, Binomial(n, p), reach `need` with room to spare:
    the smallest n >= need / p with mean - margin * standard deviation >= need."""
    p = min(max(p, 0.05), 1.0)
    n = math.ceil(need / p)
    if margin > 0:
        while n * p - margin * math.sqrt(n * p * (1 - p)) < need:
            n += 1
    return n


def counted_rewards(group, overlong):
    """Rewards that count for the group: all of them, or with "exclude" only those of finished answers.

    With "baseline" all of them count (a cut answer is a wrong answer in the group's mean and std).
    """
    return [r["reward"] for r in group["rollouts"] if overlong != "exclude" or r["finish"] == "stop"]


def gradient_rewards(group, overlong):
    """Rewards of the answers that carry a gradient: all with "wrong", the finished ones otherwise."""
    return [r["reward"] for r in group["rollouts"] if overlong == "wrong" or r["finish"] == "stop"]


def is_informative(group, overlong):
    """Some of the counted answers are right and some are wrong; no request of the group failed."""
    if any("error" in r for r in group["rollouts"]):
        return False
    rewards = counted_rewards(group, overlong)
    return 0 < sum(rewards) < len(rewards)


class Sampler:
    """Pool order: one seeded permutation per pass; the cursor survives restarts."""

    def __init__(self, path, n, seed):
        self.path, self.n, self.seed = path, n, seed
        self.state = json.load(open(path)) if os.path.exists(path) else {"epoch": 0, "cursor": 0, "p_hat": None}

    def take(self, k):
        out = []
        while len(out) < k:
            perm = list(range(self.n))
            random.Random(self.seed + self.state["epoch"]).shuffle(perm)
            room = perm[self.state["cursor"] : self.state["cursor"] + k - len(out)]
            out += [(self.state["epoch"], i) for i in room]
            self.state["cursor"] += len(room)
            if self.state["cursor"] >= self.n:
                self.state["epoch"] += 1
                self.state["cursor"] = 0
        return out

    def save(self):
        with open(self.path + ".tmp", "w") as f:
            json.dump(self.state, f)
        os.replace(self.path + ".tmp", self.path)


async def one_rollout(client, sem, args, problem, seed, want_logprobs=False):
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": f"{problem['question']}\n{MATH_INSTRUCTION}"}],
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": seed,
        "n": 1,
        "return_token_ids": True,
    }
    if want_logprobs:
        body["logprobs"] = True
    err = "no attempt"
    data = None
    async with sem:
        # Only transport problems and 5xx are retried; a timeout is not (the same seed would run again).
        for attempt in range(3):
            try:
                resp = await client.post(f"{args.base_url}/chat/completions", json=body)
            except httpx2.TimeoutException as e:
                err = f"timeout: {type(e).__name__}"
                break
            except httpx2.TransportError as e:
                err = f"{type(e).__name__}: {e}"
                await asyncio.sleep(5 * (attempt + 1))
                continue
            if resp.status_code >= 500:
                err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                await asyncio.sleep(5 * (attempt + 1))
                continue
            if resp.status_code != 200:
                err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                break
            data = resp.json()
            break
    if data is None:
        return {"error": err}
    choice = data["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    finish = choice.get("finish_reason")
    ids = choice.get("token_ids")
    prompt_ids = data.get("prompt_token_ids") or choice.get("prompt_token_ids")
    if ids is None or prompt_ids is None:
        return {"error": "server did not return token ids"}
    try:  # a grader exception (e.g. an absurdly long number) is a wrong answer, not a failed request
        ok = finish == "stop" and is_correct(content, problem["answer"])[0]
    except Exception:  # noqa: BLE001
        ok = False
    return {
        "ids": ids,
        "prompt_ids": prompt_ids,
        "finish": finish,
        "reward": 1 if ok else 0,
        "content": content,
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "usage": data.get("usage") or {},
        "gen_logprobs": [t["logprob"] for t in (choice.get("logprobs") or {}).get("content") or []]
        if want_logprobs
        else None,
    }


async def one_group(client, sem, args, problem, epoch, index, check=False):
    base = (args.step * 1_000_003 + epoch * 7919 + index) * 64
    rollouts = await asyncio.gather(
        *(one_rollout(client, sem, args, problem, base + j, want_logprobs=check and j < 4) for j in range(args.group_size))
    )
    return {"problem": problem, "epoch": epoch, "index": index, "rollouts": rollouts}


async def main_async(args):
    pool = [json.loads(line) for line in open(args.pool)]
    out_dir = os.path.join(args.run_dir, "rollouts", f"step-{args.step}")
    os.makedirs(out_dir, exist_ok=True)
    sampler = Sampler(os.path.join(args.run_dir, "sampler.json"), len(pool), args.seed)
    p_hat = sampler.state.get("p_hat") or args.p_init
    sem = asyncio.Semaphore(args.concurrency)
    limits = httpx2.Limits(max_connections=None, max_keepalive_connections=None)
    t0 = time.time()
    groups, waves = [], []
    async with httpx2.AsyncClient(limits=limits, timeout=httpx2.Timeout(args.request_timeout)) as client:
        need = args.target_groups
        for wave in range(args.max_waves):
            n = min(wave_size(need, p_hat, args.wave_margin), args.max_wave_groups)
            picks = sampler.take(n)
            print(f"{now()} wave {wave + 1}: {n} groups (informative share assumed {p_hat:.2f})", flush=True)
            done = await asyncio.gather(
                *(
                    one_group(client, sem, args, pool[i], e, i, check=wave == 0 and j < args.check_groups)
                    for j, (e, i) in enumerate(picks)
                )
            )
            groups += done
            valid = [g for g in done if not any("error" in r for r in g["rollouts"])]
            inf = [g for g in valid if is_informative(g, args.overlong)]
            waves.append({"groups": n, "valid": len(valid), "informative": len(inf), "seconds": time.time() - t0})
            have = sum(1 for g in groups if is_informative(g, args.overlong))
            print(f"{now()} wave {wave + 1} done: {len(inf)} informative of {len(valid)} valid; total {have}", flush=True)
            n_valid = sum(1 for g in groups if not any("error" in r for r in g["rollouts"]))
            errors_so_far = sum(1 for g in groups for r in g["rollouts"] if "error" in r)
            if errors_so_far > args.max_error_share * len(groups) * args.group_size:
                break  # the server is in trouble; the step is rejected below
            if have >= args.min_frac * args.target_groups:
                break
            need = args.target_groups - have
            p_hat = max(have / max(n_valid, 1), 0.02)  # size the top-up from what this step has shown
    wall = time.time() - t0

    valid = [g for g in groups if not any("error" in r for r in g["rollouts"])]
    errors = sum(1 for g in groups for r in g["rollouts"] if "error" in r)
    sums = [sum(r["reward"] for r in g["rollouts"]) for g in valid]
    informative = [g for g in valid if is_informative(g, args.overlong)]
    rng = random.Random(args.seed * 31 + args.step)
    train = list(informative)
    if len(train) > args.max_groups:
        train = rng.sample(train, args.max_groups)

    with open(os.path.join(out_dir, "train_groups.jsonl.tmp"), "w") as f:
        for g in train:
            f.write(
                json.dumps(
                    {
                        "problem_id": g["problem"]["id"],
                        "prompt_ids": g["rollouts"][0]["prompt_ids"],
                        "rollouts": [
                            {"ids": r["ids"], "reward": r["reward"], "finish": r["finish"]} for r in g["rollouts"]
                        ],
                    }
                )
                + "\n"
            )
    os.replace(os.path.join(out_dir, "train_groups.jsonl.tmp"), os.path.join(out_dir, "train_groups.jsonl"))
    # A few rollouts with the server's own log-probs, for the trainer's alignment check.
    with open(os.path.join(out_dir, "check_rollouts.jsonl"), "w") as f:
        for g in valid:
            for r in g["rollouts"]:
                if r.get("gen_logprobs"):
                    f.write(json.dumps({"prompt_ids": r["prompt_ids"], "ids": r["ids"], "finish": r["finish"],
                                        "gen_logprobs": r["gen_logprobs"]}) + "\n")
    with open(os.path.join(out_dir, "groups_all.jsonl"), "w") as f:
        for g in groups:
            f.write(
                json.dumps(
                    {
                        "problem_id": g["problem"]["id"],
                        "source": g["problem"].get("source"),
                        "epoch": g["epoch"],
                        "rewards": [r.get("reward") for r in g["rollouts"]],
                        "lengths": [len(r["ids"]) if "ids" in r else None for r in g["rollouts"]],
                        "finish": [r.get("finish", "error") for r in g["rollouts"]],
                    }
                )
                + "\n"
            )
    with open(os.path.join(out_dir, "samples_text.jsonl"), "w") as f:
        for g in rng.sample(valid, min(6, len(valid))):
            for r in g["rollouts"][:4]:
                f.write(
                    json.dumps(
                        {
                            "problem_id": g["problem"]["id"],
                            "question": g["problem"]["question"],
                            "answer": g["problem"]["answer"],
                            "reward": r["reward"],
                            "finish": r["finish"],
                            "reasoning": r["reasoning"],
                            "content": r["content"],
                        }
                    )
                    + "\n"
                )

    rollouts = [r for g in valid for r in g["rollouts"]]
    finished = [r for r in rollouts if r["finish"] == "stop"]
    lengths = sorted(len(r["ids"]) for r in rollouts) or [0]
    n_valid = max(len(valid), 1)
    tokens = sum(lengths)
    # Rewards that count under the rule in force, per group; a group is informative, all correct or
    # all wrong (no counted answer is right, which includes "no answer finished").
    counted = [counted_rewards(g, args.overlong) for g in valid]
    trained = [x for g in train for x in gradient_rewards(g, args.overlong)]
    wandb = {
        "reward": sum(r["reward"] for r in rollouts) / max(len(rollouts), 1),
        "reward_trained": sum(trained) / max(len(trained), 1),
        "groups_all_correct": sum(1 for c in counted if c and sum(c) == len(c)),
        "groups_all_wrong": sum(1 for c in counted if sum(c) == 0),
        "reward_mean": sum(r["reward"] for r in rollouts) / max(len(rollouts), 1),
        "reward_mean_finished": sum(r["reward"] for r in finished) / max(len(finished), 1),
        "groups_mixed_counting_cut_as_wrong": sum(0 < s < args.group_size for s in sums),
        "groups_mixed_among_finished": sum(is_informative(g, "exclude") for g in valid),
        "cut_answers_excluded": float(args.overlong == "exclude"),
        "cut_answers_without_gradient": float(args.overlong != "wrong"),
        "counted_answers_per_trained_group": sum(len(counted_rewards(g, args.overlong)) for g in train) / max(len(train), 1),
        "gradient_answers_per_trained_group": sum(len(gradient_rewards(g, args.overlong)) for g in train) / max(len(train), 1),
        "groups_sampled": len(valid),
        "groups_informative": len(informative),
        "groups_trained": len(train),
        "share_informative": len(informative) / n_valid,
        "share_all_correct": sum(s == args.group_size for s in sums) / n_valid,
        "share_all_wrong": sum(s == 0 for s in sums) / n_valid,
        "solved_at_least_once": sum(s > 0 for s in sums) / n_valid,
        "response_tokens_mean": tokens / max(len(rollouts), 1),
        "response_tokens_median": lengths[len(lengths) // 2],
        "response_tokens_p90": lengths[int(0.9 * (len(lengths) - 1))],
        "share_truncated": sum(r["finish"] != "stop" for r in rollouts) / max(len(rollouts), 1),
        "tokens_generated": tokens,
        "seconds": wall,
        "tokens_per_s": tokens / max(wall, 1e-9),
        "waves": len(waves),
        "request_errors": errors,
        "pool_pass": sampler.state["epoch"] + sampler.state["cursor"] / len(pool),
    }
    correct_len = [len(r["ids"]) for r in rollouts if r["reward"]]
    wrong_len = [len(r["ids"]) for r in rollouts if not r["reward"]]
    if correct_len:
        wandb["response_tokens_mean_correct"] = statistics.mean(correct_len)
    if wrong_len:
        wandb["response_tokens_mean_wrong"] = statistics.mean(wrong_len)
    meta = {
        "step": args.step,
        "wandb": wandb,
        "waves": waves,
        "reward_sum_histogram": [sums.count(k) for k in range(args.group_size + 1)],
        "args": {k: v for k, v in vars(args).items()},
        "finished": now(),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    observed = len(informative) / n_valid
    prior = sampler.state.get("p_hat") or args.p_init
    sampler.state["p_hat"] = max(0.5 * prior + 0.5 * observed, 0.02)
    sampler.save()
    n_requests = len(groups) * args.group_size
    if errors > args.max_error_share * n_requests:
        print(f"{now()} {errors} of {n_requests} requests failed; step rejected", flush=True)
        return 2
    if len(train) < args.min_frac * args.target_groups:
        print(f"{now()} only {len(train)} informative groups after {len(waves)} waves; step rejected", flush=True)
        return 1
    open(os.path.join(out_dir, "ROLLOUT_DONE"), "w").close()
    print(f"{now()} step {args.step}: " + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in wandb.items()}), flush=True)
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--pool", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--group-size", type=int, default=16)
    p.add_argument("--target-groups", type=int, default=128, help="informative groups wanted per step")
    p.add_argument("--min-frac", type=float, default=0.75, help="sample until this share of the target is informative")
    p.add_argument("--max-groups", type=int, default=160, help="cap on trained groups per step")
    p.add_argument("--max-waves", type=int, default=3, help="a step still short after this many waves is rejected")
    p.add_argument("--wave-margin", type=float, default=0.0,
                   help="size a wave this many standard deviations above what the target needs on average")
    p.add_argument("--max-wave-groups", type=int, default=640)
    p.add_argument("--overlong", choices=("wrong", "exclude", "baseline"), default="wrong",
                   help="answers cut at the context limit: a wrong answer, not graded at all, or a wrong "
                        "answer in the group statistics that carries no gradient")
    p.add_argument("--p-init", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--concurrency", type=int, default=2000)
    p.add_argument("--request-timeout", type=float, default=5400)
    p.add_argument("--max-error-share", type=float, default=0.01, help="reject the step above this share of failed requests")
    p.add_argument("--check-groups", type=int, default=2, help="groups whose first 4 rollouts also return log-probs")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    sys.exit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
