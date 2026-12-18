"""Keep the generated parts of the RL experiment log up to date.

    python update_log.py --run-dir <run> --log <log.md> [--note-title "..." --note-file <text file>]

Rewrites the blocks between `<!-- AUTO:name -->` and `<!-- /AUTO:name -->` (status, eval, rollouts,
training) from the files of the run, and can append a dated note above `<!-- /JOURNAL -->`. Nothing else
in the log is touched. The file is rewritten only if something changed, under a lock, with an atomic
replace. Times are UTC.
"""
import argparse
import calendar
import fcntl
import glob
import json
import math
import os
import re
import statistics
import time

REFERENCE = "| Granite 4.2 3B (reference, same eval) | - | 80.7 +- 3.9 / 86.7 | 78.0 +- 4.5 / 86.7 | 79.3 / 86.7 | - | - | - | - |"
ASSUMED_EVAL_S = 2400


def utc(ts=None):
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(ts))


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def config(run_dir):
    out = {}
    try:
        for line in open(os.path.join(run_dir, "config.env")):
            if "=" in line:
                k, v = line.strip().split("=", 1)
                out[k] = v
    except OSError:
        pass
    return out


def step_dirs(run_dir):
    out = {}
    for d in glob.glob(os.path.join(run_dir, "rollouts", "step-*")):
        m = re.fullmatch(r"step-(\d+)", os.path.basename(d))
        if m:
            out[int(m.group(1))] = d
    return dict(sorted(out.items()))


def driver_events(log_path):
    """Last 'step K done' line per K, and the validation periods, from the driver log."""
    done, evals, open_eval = {}, {}, None
    try:
        lines = open(log_path, errors="replace").read().split("\n")
    except OSError:
        return done, evals, None, ""
    last = ""
    for line in lines:
        m = re.match(r"=== (\S+) (.*) ===$", line)
        if not m:
            continue
        ts = calendar.timegm(time.strptime(m.group(1), "%Y-%m-%dT%H:%M:%SZ"))
        text = m.group(2)
        last = f"{m.group(1)} {text}"
        if open_eval is not None:
            if text.startswith(("trainer start", "GRPO run ended")):
                evals[open_eval[0]] = ts - open_eval[1]
                open_eval = None
            elif text.startswith("failure"):
                open_eval = None
        s = re.match(r"step (\d+) done: rollouts (\d+) s, training (\d+) s", text)
        if s:
            done[int(s.group(1))] = {"end": ts, "rollouts_s": int(s.group(2)), "training_s": int(s.group(3))}
        v = re.match(r"validating step (\d+)", text)
        if v:
            open_eval = (int(v.group(1)), ts)
    return done, evals, open_eval, last


def driver_alive(run_name):
    for d in glob.glob("/proc/[0-9]*"):
        try:
            cmd = open(os.path.join(d, "cmdline"), "rb").read().replace(b"\0", b" ").decode(errors="replace")
            if cmd != "bash ./run_grpo.sh ":
                continue
            env = open(os.path.join(d, "environ"), "rb").read().split(b"\0")
            if f"RUN_NAME={run_name}".encode() in env:
                return True
        except OSError:
            continue
    return False


def eval_rows(run_dir):
    rows = {}
    for d in glob.glob(os.path.join(run_dir, "eval", "step-*")):
        m = re.fullmatch(r"step-(\d+)", os.path.basename(d))
        metrics = read_json(os.path.join(d, "wandb_metrics.json"))
        if not m or not metrics or "aime25/pass@1" not in metrics or "aime26/pass@1" not in metrics:
            continue
        for bench in ("aime25", "aime26"):
            solved = {}
            try:
                for line in open(os.path.join(d, bench, "scores.jsonl")):
                    r = json.loads(line)
                    solved[r["problem_id"]] = solved.get(r["problem_id"], False) or bool(r["passed"])
            except (OSError, ValueError, KeyError):
                solved = {}
            metrics[f"{bench}/pass@5"] = 100.0 * sum(solved.values()) / len(solved) if solved else None
            runs = [metrics[k] for k in sorted(metrics) if re.fullmatch(rf"{bench}/run\d+", k)]
            if len(runs) > 1:  # the stored std is already rounded to two digits
                metrics[f"{bench}/pass@1_std"] = statistics.pstdev(runs)
        rows[int(m.group(1))] = metrics
    return dict(sorted(rows.items()))


def num(v, fmt):
    return "-" if v is None else format(v, fmt)


def eval_block(run_dir):
    rows = eval_rows(run_dir)
    out = [
        "| Policy | Steps trained | AIME 2025 pass@1 / pass@5 | AIME 2026 pass@1 / pass@5 | Mean pass@1 / pass@5 "
        "| maj@5 (25 / 26) | Truncated at 131,072 (25 / 26) | Mean completion tokens (25 / 26) "
        "| pass@1 if answers over 32,768 tokens count as wrong (25 / 26) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for step, m in rows.items():
        label = re.search(r"-(RL\d+)-", os.path.basename(run_dir.rstrip("/")) + "-")
        name = "MB3 step 4800 (start of RL)" if step == 0 else f"{label.group(1) if label else 'RL'} after {step} steps"
        p5 = [m.get("aime25/pass@5"), m.get("aime26/pass@5")]
        mean5 = None if None in p5 else (p5[0] + p5[1]) / 2
        out.append(
            f"| {name} | {step} "
            f"| {m['aime25/pass@1']:.1f} +- {m['aime25/pass@1_std']:.1f} / {num(p5[0], '.1f')} "
            f"| {m['aime26/pass@1']:.1f} +- {m['aime26/pass@1_std']:.1f} / {num(p5[1], '.1f')} "
            f"| {(m['aime25/pass@1'] + m['aime26/pass@1']) / 2:.1f} / {num(mean5, '.1f')} "
            f"| {num(m.get('aime25/maj@5'), '.1f')} / {num(m.get('aime26/maj@5'), '.1f')} "
            f"| {100 * m['aime25/truncated_frac']:.1f}% / {100 * m['aime26/truncated_frac']:.1f}% "
            f"| {m['aime25/mean_completion_tokens'] / 1000:.1f}K / {m['aime26/mean_completion_tokens'] / 1000:.1f}K "
            f"| {num(m.get('aime25/pass@1_cap32k'), '.1f')} / {num(m.get('aime26/pass@1_cap32k'), '.1f')} |"
        )
    out.append(REFERENCE)
    if len(rows) > 1:
        base = rows.get(0)
        last_step = max(rows)
        if base and last_step > 0:
            m = rows[last_step]
            d25 = m["aime25/pass@1"] - base["aime25/pass@1"]
            d26 = m["aime26/pass@1"] - base["aime26/pass@1"]
            out += ["", f"Change from the start to {last_step} steps, pass@1: AIME 2025 {d25:+.1f}, AIME 2026 {d26:+.1f}, "
                        f"mean {(d25 + d26) / 2:+.1f} (one evaluation of 30 problems x 5 samples; see the note on noise)."]
    return "\n".join(out)


def sampling_rule(args):
    target = args.get("target_groups", 128)
    low = math.ceil(args.get("min_frac", 0.75) * target)
    high = args.get("max_groups", 160)
    size = f"exactly {target}" if low == high == target else f"{low} to {high}"
    rule = {"exclude": "; cut answers left out", "baseline": "; cut answers = wrong in the group average, no gradient"}
    return size + rule.get(args.get("overlong"), "; cut answers = wrong")


def finished_accuracy(step_dir):
    """Share of right answers among the answers that finished, from the per-group record of the step."""
    right = finished = 0
    try:
        for line in open(os.path.join(step_dir, "groups_all.jsonl")):
            g = json.loads(line)
            for r, f in zip(g["rewards"], g["finish"]):
                if f == "stop" and r is not None:
                    finished += 1
                    right += r
    except (OSError, ValueError, KeyError):
        return None
    return right / finished if finished else None


def rollout_block(run_dir):
    context = int(config(run_dir).get("ROLLOUT_CONTEXT", 32768))
    out = [
        "| Step | Rollouts finished | Groups to train on (rule) | Waves | Groups sampled | Informative under the rule "
        "| Trained on | All correct | All wrong | Reward mean (cut = wrong) | Right among finished answers "
        f"| Cut at {context:,} | Mean answer tokens (correct / wrong) | Tokens generated | Rollout time | Share of pool seen |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for step, d in step_dirs(run_dir).items():
        meta = read_json(os.path.join(d, "meta.json"))
        if not meta or not os.path.exists(os.path.join(d, "ROLLOUT_DONE")):
            continue
        w = meta["wandb"]
        out.append(
            f"| {step} | {meta['finished'][:16].replace('T', ' ')} | {sampling_rule(meta.get('args', {}))} | {w['waves']} "
            f"| {w['groups_sampled']} | {w['groups_informative']} ({100 * w['share_informative']:.1f}%) | {w['groups_trained']} "
            f"| {100 * w['share_all_correct']:.1f}% | {100 * w['share_all_wrong']:.1f}% | {w['reward_mean']:.3f} "
            f"| {num(finished_accuracy(d), '.3f')} "
            f"| {100 * w['share_truncated']:.1f}% | {w['response_tokens_mean'] / 1000:.1f}K "
            f"({w.get('response_tokens_mean_correct', 0) / 1000:.1f}K / {w.get('response_tokens_mean_wrong', 0) / 1000:.1f}K) "
            f"| {w['tokens_generated'] / 1e6:.1f}M | {w['seconds'] / 60:.0f} min | {100 * w['pool_pass']:.1f}% |"
        )
    return "\n".join(out)


def training_block(run_dir):
    out = [
        "| Step | Updates | Groups / answers trained on | Answer tokens trained on | Gradient norm, mean / max (clip at 1.0) "
        "| Tokens outside the clip range, last update | Approx. KL, last update | Largest abs. log-ratio "
        "| Tokens held by clip_ratio_c | Largest abs. log-ratio in the first update (must be 0) "
        "| Sampler vs trainer log-prob, mean abs. difference | Old log-probs / updates (s) | GPU memory peak / at rest (GiB) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for step, d in step_dirs(run_dir).items():
        tm = read_json(os.path.join(d, "train_metrics.json"))
        if not tm or not os.path.exists(os.path.join(d, "TRAIN_DONE")):
            continue
        m = tm["metrics"]
        out.append(
            f"| {step} | {m['train/updates']} | {m.get('train/groups', m.get('rollout/groups_trained'))} / {m['train/rollouts']} "
            f"| {m['train/response_tokens'] / 1e6:.1f}M "
            f"| {m['train/grad_norm']:.3f} / {m['train/grad_norm_max']:.3f} "
            f"| {100 * m['train/clip_frac_last_update']:.2f}% | {m['train/approx_kl_last_update']:.5f} "
            f"| {m['train/max_abs_log_ratio']:.1f} | {m['train/tokens_capped_by_clip_c']:.0f} "
            f"| {m['check/first_update_max_abs_log_ratio']:.3f} "
            f"| {num(m.get('check/gen_vs_trainer_logprob_absdiff_mean'), '.4f')} "
            f"| {m['time/old_logprobs_s']:.0f} / {m['time/updates_s']:.0f} "
            f"| {m['mem/peak_gib']:.0f} / {m['mem/rest_reserved_gib']:.0f} |"
        )
    return "\n".join(out)


def status_block(run_dir, driver_log):
    cfg = config(run_dir)
    name = os.path.basename(run_dir.rstrip("/"))
    total = int(cfg.get("TOTAL_STEPS", 0))
    every = int(cfg.get("EVAL_EVERY", 0)) or total
    dirs = step_dirs(run_dir)
    trained = sum(1 for d in dirs.values() if os.path.exists(os.path.join(d, "TRAIN_DONE")))
    done, eval_s, open_eval, last = driver_events(driver_log)
    evals = eval_rows(run_dir)
    alive = driver_alive(name)
    saved = (read_json(os.path.join(run_dir, "state", "LATEST")) if os.path.exists(os.path.join(run_dir, "state", "LATEST")) else 0) or 0

    if not alive:
        phase = "driver not running" + (" (run complete)" if trained >= total and total in evals else "")
    elif open_eval is not None:
        phase = f"validating the policy after {open_eval[0]} steps (AIME 2025 / 2026, reference eval)"
    elif os.path.exists(os.path.join(dirs.get(trained, ""), "ROLLOUT_DONE")):
        phase = f"policy updates of step {trained}"
    else:
        phase = f"sampling rollouts for step {trained}"

    # Step times only of steps sampled under the rule in force now (the rule changes the time per step).
    def rule_of(step_index):
        meta = read_json(os.path.join(dirs.get(step_index, ""), "meta.json")) or {}
        return sampling_rule(meta.get("args", {}))

    timed = [(k, v) for k, v in sorted(done.items()) if v["rollouts_s"] > 120]
    if timed:
        timed = [(k, v) for k, v in timed if rule_of(k - 1) == rule_of(timed[-1][0] - 1)]
    recent = [v["rollouts_s"] + v["training_s"] for k, v in timed][-3:]
    per_step = sum(recent) / len(recent) if recent else None
    lines = [
        f"- Data as of {utc()} (this block and the three tables below are regenerated by `rl/grpo/update_log.py`).",
        f"- Run `{name}`: {trained} of {total} steps trained; last saved state: step {saved}; "
        f"driver {'running' if alive else 'NOT running'}; now: {phase}.",
    ]
    if per_step:
        steps_left = max(total - trained, 0)
        evals_left = sum(1 for s in range(every, total + 1, every) if s not in evals) if every else 0
        eval_each = sum(eval_s.values()) / len(eval_s) if eval_s else ASSUMED_EVAL_S
        if alive and (steps_left or evals_left):
            eta = time.time() + steps_left * per_step + evals_left * eval_each
            if open_eval is not None:
                eta -= min(time.time() - open_eval[1], eval_each)
            lines.append(
                f"- Mean time of the last {len(recent)} step(s) under the current sampling rule: {per_step / 60:.0f} min "
                f"(rollouts + updates). Rough end of the run: {utc(eta)} "
                f"({steps_left} steps and {evals_left} validation(s) of about {eval_each / 60:.0f} min left)."
            )
        else:
            lines.append(f"- Mean time of the last {len(recent)} steps: {per_step / 60:.0f} min (rollouts + updates).")
    if last:
        lines.append(f"- Last driver message: `{last[:220]}`")
    return "\n".join(lines)


def replace_block(text, name, body):
    pattern = re.compile(rf"(<!-- AUTO:{name} -->\n).*?(\n<!-- /AUTO:{name} -->)", re.S)
    if not pattern.search(text):
        raise SystemExit(f"block AUTO:{name} not found in the log")
    return pattern.sub(lambda m: m.group(1) + body + m.group(2), text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--log", required=True)
    p.add_argument("--driver-log", default=None)
    p.add_argument("--note-title", default=None)
    p.add_argument("--note-file", default=None)
    args = p.parse_args()
    run_dir = args.run_dir.rstrip("/")
    driver_log = args.driver_log or f"/mnt/shared/shuo/logs/rl/{os.path.basename(run_dir)}.log"

    with open(args.log + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = open(args.log).read()
        new = old
        blocks = {"EVAL": eval_block(run_dir), "ROLLOUTS": rollout_block(run_dir), "TRAINING": training_block(run_dir)}
        for name, body in blocks.items():
            new = replace_block(new, name, body)
        if args.note_title:
            body = open(args.note_file).read().strip() if args.note_file else ""
            entry = f"### {utc()} - {args.note_title}\n\n{body}\n\n"
            if "<!-- /JOURNAL -->" not in new:
                raise SystemExit("journal end marker not found in the log")
            new = new.replace("<!-- /JOURNAL -->", entry + "<!-- /JOURNAL -->")
        status = status_block(run_dir, driver_log)

        def without_clock(s):
            return re.sub(r"Data as of [^(]*\(", "(", re.sub(r"Rough end of the run: [^(]*\(", "(", s))

        current = re.search(r"<!-- AUTO:STATUS -->\n(.*?)\n<!-- /AUTO:STATUS -->", new, re.S)
        if current is None:
            raise SystemExit("block AUTO:STATUS not found in the log")
        # The clock alone is no reason to rewrite the file.
        if new != old or without_clock(current.group(1)) != without_clock(status):
            new = replace_block(new, "STATUS", status)
            new = re.sub(r"Last updated: [^\n]*", f"Last updated: {utc()}", new, count=1)
            with open(args.log + ".tmp", "w") as f:
                f.write(new)
            os.replace(args.log + ".tmp", args.log)
            print(f"{utc()} log updated")


if __name__ == "__main__":
    main()
