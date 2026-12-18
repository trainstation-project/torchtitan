"""Checks of the dynamic sampling in rollout.py, without a server (the groups are made up).

    cd /mnt/shared/shuo/eval_pr/torchtitan-sft/post_train_eval/reasoning && \
        .venv/bin/python /mnt/shared/shuo/rl/grpo/test_rollout.py
"""
import argparse
import asyncio
import json
import math
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rollout as R  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def tail(n, p, need):
    """P(Binomial(n, p) >= need)."""
    return sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(need, n + 1))


# ---- wave size -------------------------------------------------------------------------------------
grid = [(need, p) for need in (1, 5, 37, 128) for p in (0.05, 0.3, 0.55, 0.57, 0.9, 1.0)]
check("no margin: the wave is need / share, rounded up",
      all(R.wave_size(need, p, 0.0) == math.ceil(need / p) for need, p in grid))
ok = True
for need, p in grid:
    n = R.wave_size(need, p, 2.0)
    ok &= n * p - 2.0 * math.sqrt(n * p * (1 - p)) >= need
    ok &= n == math.ceil(need / p) or (n - 1) * p - 2.0 * math.sqrt((n - 1) * p * (1 - p)) < need
check("margin 2: smallest wave whose mean minus two standard deviations reaches the target", ok)
check("a larger margin never gives a smaller wave",
      all(R.wave_size(need, p, 1.0) <= R.wave_size(need, p, 2.0) <= R.wave_size(need, p, 3.0) for need, p in grid))
n0, n2 = R.wave_size(128, 0.57, 0.0), R.wave_size(128, 0.57, 2.0)
check("128 groups at a share of 0.57: one wave is enough about half the time without margin, almost always with it",
      0.4 < tail(n0, 0.57, 128) < 0.6 and tail(n2, 0.57, 128) > 0.97,
      f"{n0} groups -> {tail(n0, 0.57, 128):.3f}; {n2} groups -> {tail(n2, 0.57, 128):.3f}")
check("a share below 0.05 is treated as 0.05", R.wave_size(10, 0.0, 0.0) == 200)


# ---- the sampling loop, with made-up groups ----------------------------------------------------------
def fake_group_maker(share, calls, cut=0.0):
    """Groups with right and wrong finished answers with probability `share`; each answer is cut at the
    context limit (finish "length", reward 0) with probability `cut`."""
    async def fake_group(client, sem, args, problem, epoch, index, check=False):
        calls.append((epoch, index))
        rng = random.Random(index * 7919 + args.step)
        if rng.random() < share:
            k = rng.randrange(1, args.group_size)  # some right, some wrong
        else:
            k = args.group_size if rng.random() < 0.9 else 0
        rewards = [1] * k + [0] * (args.group_size - k)
        rng.shuffle(rewards)
        finish = ["length" if rng.random() < cut else "stop" for _ in rewards]
        rewards = [r if f == "stop" else 0 for r, f in zip(rewards, finish)]
        return {
            "problem": problem, "epoch": epoch, "index": index,
            "rollouts": [{"ids": [7, 8, 9], "prompt_ids": [1, 2], "finish": f, "reward": r, "content": "",
                          "reasoning": "", "usage": {}, "gen_logprobs": None} for r, f in zip(rewards, finish)],
        }
    return fake_group


def run(tmp, name, share, cut=0.0, **over):
    run_dir = os.path.join(tmp, name)
    os.makedirs(run_dir)
    pool = os.path.join(tmp, name + ".jsonl")
    with open(pool, "w") as f:
        for i in range(5000):
            f.write(json.dumps({"id": f"p{i}", "question": "q", "answer": "1", "source": "s"}) + "\n")
    args = dict(run_dir=run_dir, step=3, pool=pool, model="m", base_url="http://127.0.0.1:9/v1", group_size=16,
                target_groups=128, min_frac=1.0, max_groups=128, max_waves=10, max_wave_groups=640, wave_margin=2.0,
                p_init=0.57, temperature=1.0, top_p=1.0, concurrency=64, request_timeout=5, max_error_share=0.01,
                check_groups=2, seed=0, overlong="wrong")
    args.update(over)
    calls = []
    R.one_group = fake_group_maker(share, calls, cut)
    rc = asyncio.run(R.main_async(argparse.Namespace(**args)))
    out = os.path.join(run_dir, "rollouts", "step-3")
    train = [json.loads(line) for line in open(os.path.join(out, "train_groups.jsonl"))]
    every = [json.loads(line) for line in open(os.path.join(out, "groups_all.jsonl"))]
    meta = json.load(open(os.path.join(out, "meta.json")))
    state = json.load(open(os.path.join(run_dir, "sampler.json")))
    return rc, train, every, meta, state, calls, os.path.exists(os.path.join(out, "ROLLOUT_DONE"))


def informative(g):
    return 0 < sum(r["reward"] for r in g["rollouts"]) < len(g["rollouts"])


with tempfile.TemporaryDirectory() as tmp:
    rc, train, every, meta, state, calls, done = run(tmp, "strict", 0.57)
    n_inf = sum(0 < sum(g["rewards"]) < 16 for g in every)
    check("full dynamic sampling: the step is accepted", rc == 0 and done)
    check("exactly 128 groups are trained on, all of them informative, none twice",
          len(train) == 128 and all(informative(g) for g in train) and len({g["problem_id"] for g in train}) == 128,
          f"{len(every)} sampled, {n_inf} informative, {len(train)} trained, {meta['wandb']['waves']} wave(s)")
    check("the trained groups come from the groups sampled in this step",
          {g["problem_id"] for g in train} <= {g["problem_id"] for g in every} and n_inf >= 128)
    check("no problem is sampled twice and the cursor moved by the number of groups sampled",
          len(set(calls)) == len(calls) == len(every) == state["cursor"])
    check("the metrics count what was written",
          meta["wandb"]["groups_trained"] == 128 and meta["wandb"]["groups_informative"] == n_inf
          and meta["wandb"]["groups_sampled"] == len(every))
    first = R.wave_size(128, 0.57, 2.0)
    check("first wave sized with the margin", meta["waves"][0]["groups"] == first, f"{first} groups")

    # The share assumed is far too high: the first wave falls short and later waves must fill the batch.
    rc, train, every, meta, state, calls, done = run(tmp, "topup", 0.30, p_init=0.95)
    check("a short first wave is topped up to exactly 128 informative groups",
          rc == 0 and done and len(train) == 128 and all(informative(g) for g in train) and meta["wandb"]["waves"] >= 2,
          f"waves {[(w['groups'], w['informative']) for w in meta['waves']]}")
    w1, w2 = meta["waves"][0], meta["waves"][1]
    expected = R.wave_size(128 - w1["informative"], w1["informative"] / w1["valid"], 2.0)
    check("the top-up wave is sized for what is still missing, from the share this step has shown",
          w2["groups"] == expected and len(set(calls)) == len(calls) == state["cursor"], f"{expected} groups")

    # Not enough waves allowed: the step must be rejected, not trained on a smaller batch.
    rc, train, every, meta, state, calls, done = run(tmp, "short", 0.30, p_init=0.95, max_waves=1)
    check("a step that cannot fill the batch is rejected", rc == 1 and not done and len(train) < 128,
          f"{len(train)} informative groups, return code {rc}")

    # The earlier setting (accept from 75% of the target, cap 160, no margin) still behaves as before.
    rc, train, every, meta, state, calls, done = run(tmp, "loose", 0.57, min_frac=0.75, max_groups=160, max_waves=3,
                                                     wave_margin=0.0)
    check("earlier setting: one wave of 128 / share, every informative group trained",
          rc == 0 and done and meta["wandb"]["waves"] == 1 and len(every) == math.ceil(128 / 0.57)
          and len(train) == sum(0 < sum(g["rewards"]) < 16 for g in every) and 96 <= len(train) <= 160,
          f"{len(every)} sampled, {len(train)} trained")

    # ---- answers cut at the context limit are not graded (--overlong exclude)
    def mixed_finished(g):
        rewards = [r["reward"] for r in g["rollouts"] if r["finish"] == "stop"]
        return 0 < sum(rewards) < len(rewards)

    def mixed_all(g):
        return 0 < sum(r["reward"] for r in g["rollouts"]) < len(g["rollouts"])

    g1 = {"rollouts": [{"reward": 1, "finish": "stop"}, {"reward": 1, "finish": "stop"}, {"reward": 0, "finish": "length"}]}
    g2 = {"rollouts": [{"reward": 1, "finish": "stop"}, {"reward": 0, "finish": "stop"}, {"reward": 0, "finish": "length"}]}
    g3 = {"rollouts": [{"reward": 0, "finish": "length"}, {"reward": 0, "finish": "length"}]}
    g4 = {"rollouts": [{"reward": 1, "finish": "stop"}, {"error": "x"}]}
    check("a group that is mixed only because an answer was cut is informative when cut answers count as wrong, not when they are left out",
          R.is_informative(g1, "wrong") and not R.is_informative(g1, "exclude")
          and R.is_informative(g2, "wrong") and R.is_informative(g2, "exclude")
          and not R.is_informative(g3, "wrong") and not R.is_informative(g3, "exclude")
          and not R.is_informative(g4, "wrong") and R.counted_rewards(g2, "exclude") == [1, 0])

    rc, train, every, meta, state, calls, done = run(tmp, "exclude", 0.57, cut=0.15, overlong="exclude", p_init=0.40)
    w = meta["wandb"]
    only_cut = sum(1 for g in train if not mixed_finished(g))
    check("exclude: exactly 128 groups trained on, each with right and wrong finished answers",
          rc == 0 and done and len(train) == 128 and only_cut == 0,
          f"{len(every)} sampled, {w['groups_mixed_among_finished']} mixed among finished, "
          f"{w['groups_mixed_counting_cut_as_wrong']} mixed if cut = wrong, {w['waves']} wave(s)")
    n_fin = sum(f == "stop" for g in every for f in g["finish"])
    n_right = sum(r for g in every for r, f in zip(g["rewards"], g["finish"]) if f == "stop")
    check("exclude: the metrics describe that rule",
          w["groups_informative"] == w["groups_mixed_among_finished"] <= w["groups_mixed_counting_cut_as_wrong"]
          and w["cut_answers_excluded"] == 1.0 and abs(w["reward_mean_finished"] - n_right / n_fin) < 1e-12
          and w["reward_mean_finished"] > w["reward_mean"] and 2 <= w["counted_answers_per_trained_group"] < 16
          and abs(state["p_hat"] - (0.5 * 0.40 + 0.5 * w["groups_informative"] / len(every))) < 1e-12,
          f"right among finished {w['reward_mean_finished']:.3f}, among all {w['reward_mean']:.3f}, "
          f"{w['counted_answers_per_trained_group']:.1f} counted answers per trained group")
    fin = [[r for r, f in zip(g["rewards"], g["finish"]) if f == "stop"] for g in every]
    trained = [r["reward"] for g in train for r in g["rollouts"] if r["finish"] == "stop"]
    check("exclude: reward, reward of the trained answers, groups all correct / all wrong among finished answers",
          abs(w["reward"] - w["reward_mean"]) < 1e-12 and abs(w["reward_trained"] - sum(trained) / len(trained)) < 1e-12
          and w["groups_all_correct"] == sum(1 for c in fin if c and all(c)) > 0
          and w["groups_all_wrong"] == sum(1 for c in fin if not any(c)) > 0
          and w["groups_informative"] + w["groups_all_correct"] + w["groups_all_wrong"] == w["groups_sampled"],
          f"{w['groups_sampled']} sampled = {w['groups_informative']} informative + {w['groups_all_correct']} all correct "
          f"+ {w['groups_all_wrong']} all wrong; reward {w['reward']:.3f}, of the trained answers {w['reward_trained']:.3f}")

    rc, train, every, meta, state, calls, done = run(tmp, "cutwrong", 0.57, cut=0.15)
    w = meta["wandb"]
    check("cut answers counted as wrong: groups mixed only through a cut answer are trained on too",
          rc == 0 and done and len(train) == 128 and all(mixed_all(g) for g in train)
          and any(not mixed_finished(g) for g in train) and w["cut_answers_excluded"] == 0.0
          and w["groups_informative"] == w["groups_mixed_counting_cut_as_wrong"],
          f"{sum(not mixed_finished(g) for g in train)} of 128 trained groups are mixed only through cut answers")
    check("cut answers counted as wrong: the group counts follow that rule",
          w["groups_all_correct"] == sum(1 for g in every if sum(g["rewards"]) == 16)
          and w["groups_all_wrong"] == sum(1 for g in every if sum(g["rewards"]) == 0)
          and w["groups_informative"] + w["groups_all_correct"] + w["groups_all_wrong"] == w["groups_sampled"],
          f"{w['groups_all_correct']} all correct, {w['groups_all_wrong']} all wrong of {w['groups_sampled']}")

    # ---- cut answers count as wrong in the group statistics but carry no gradient (--overlong baseline)
    check("baseline: a group is informative exactly when it is with cut answers counted as wrong",
          all(R.is_informative(g, "baseline") == R.is_informative(g, "wrong") for g in (g1, g2, g3, g4))
          and R.is_informative(g1, "baseline") and R.counted_rewards(g1, "baseline") == [1, 1, 0]
          and R.gradient_rewards(g1, "baseline") == [1, 1] and R.gradient_rewards(g1, "exclude") == [1, 1]
          and R.gradient_rewards(g1, "wrong") == [1, 1, 0])
    rc, train, every, meta, state, calls, done = run(tmp, "baseline", 0.57, cut=0.15, overlong="baseline")
    w = meta["wandb"]
    grad = [r["reward"] for g in train for r in g["rollouts"] if r["finish"] == "stop"]
    check("baseline: exactly 128 groups, mixed when cut answers count as wrong, some mixed only through cut answers",
          rc == 0 and done and len(train) == 128 and all(mixed_all(g) for g in train)
          and any(not mixed_finished(g) for g in train)
          and w["groups_informative"] == w["groups_mixed_counting_cut_as_wrong"] > w["groups_mixed_among_finished"],
          f"{sum(not mixed_finished(g) for g in train)} of 128 trained groups are mixed only through cut answers")
    check("baseline: the metrics describe that rule",
          w["cut_answers_excluded"] == 0.0 and w["cut_answers_without_gradient"] == 1.0
          and w["counted_answers_per_trained_group"] == 16
          and abs(w["gradient_answers_per_trained_group"] - len(grad) / 128) < 1e-12 and len(grad) / 128 < 16
          and abs(w["reward_trained"] - sum(grad) / len(grad)) < 1e-12
          and w["groups_all_correct"] == sum(1 for g in every if sum(g["rewards"]) == 16)
          and w["groups_all_wrong"] == sum(1 for g in every if sum(g["rewards"]) == 0)
          and w["groups_informative"] + w["groups_all_correct"] + w["groups_all_wrong"] == w["groups_sampled"],
          f"{w['gradient_answers_per_trained_group']:.1f} answers with a gradient per trained group, "
          f"reward of those {w['reward_trained']:.3f}")
    rc, train, every, meta, state, calls, done = run(tmp, "cutwrong2", 0.57, cut=0.15)
    w = meta["wandb"]
    check("the other rules report the new metrics consistently",
          w["cut_answers_without_gradient"] == 0.0 and w["gradient_answers_per_trained_group"] == 16
          and w["counted_answers_per_trained_group"] == 16)

print(f"\n{'ALL PASSED' if not FAILED else 'FAILED: ' + '; '.join(FAILED)}")
sys.exit(1 if FAILED else 0)
