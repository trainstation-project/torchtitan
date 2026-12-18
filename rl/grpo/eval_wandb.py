"""Put the validation results of a GRPO run into its training wandb run.

The validation of the policy after N steps is logged at rl_step = N, the x axis of the training run,
so it sits next to the rollout numbers of the same policy. Metric names are those of
sft/log_eval_wandb.py (aime25/pass@1, aime26/pass@1, ...). Added from scores.jsonl, with k samples per
problem: <bench>/avg@k (share of passed samples, i.e. pass@1 averaged over the k samples),
<bench>/pass@k (share of problems with at least one passed sample), and aime/avg@k, aime/pass@k over
the problems of all AIME years together.

A marker file per validation lists the metrics already logged, so nothing is logged twice and a
metric added later is filled in for the earlier validations. Call this only while no other
process writes to the run: the trainer calls log_pending() at its start, the driver runs the command
line form after a validation, when the trainer has left.

    python eval_wandb.py <run_dir> <run_name> <wandb_project>
"""
import glob
import json
import os
import sys

KEY_FILE = "/root/.wandb_key"
MARKER = "LOGGED_TO_TRAIN_RUN"


def by_problem(scores_path):
    """problem id -> [passed] over its samples."""
    out = {}
    with open(scores_path) as f:
        for line in f:
            row = json.loads(line)
            out.setdefault(row["problem_id"], []).append(bool(row["passed"]))
    return out


def sample_metrics(problems, prefix):
    """avg@k and pass@k in percent for {problem: [passed]} with k samples per problem."""
    if not problems:
        return {}
    k = max(len(v) for v in problems.values())
    if k < 2:
        return {}
    n_samples = sum(len(v) for v in problems.values())
    return {
        f"{prefix}/avg@{k}": round(100.0 * sum(sum(v) for v in problems.values()) / n_samples, 2),
        f"{prefix}/pass@{k}": round(100.0 * sum(any(v) for v in problems.values()) / len(problems), 2),
    }


def all_metrics(d):
    """(metrics of the first version of this file, all metrics) of one validation directory."""
    with open(os.path.join(d, "wandb_metrics.json")) as f:
        metrics = json.load(f)
    metrics.pop("train_step", None)
    first = set(metrics)
    aime = {}
    for bench in sorted(os.listdir(d)):
        scores = os.path.join(d, bench, "scores.jsonl")
        if not os.path.exists(scores):
            continue
        problems = by_problem(scores)
        own = sample_metrics(problems, bench)
        metrics.update(own)
        first |= {k for k in own if "/pass@" in k}
        if bench.startswith("aime"):
            aime.update({(bench, pid): v for pid, v in problems.items()})
    metrics.update(sample_metrics(aime, "aime"))
    return first, metrics


def pending_rows(run_dir):
    """[(eval dir, metrics not yet in the training run, all metric names)] per finished validation."""
    rows = []
    for path in glob.glob(os.path.join(run_dir, "eval", "step-*", "wandb_metrics.json")):
        d = os.path.dirname(path)
        n = os.path.basename(d)[len("step-"):]
        if not n.isdigit():
            continue
        first, metrics = all_metrics(d)
        logged = set()
        marker = os.path.join(d, MARKER)
        if os.path.exists(marker):
            with open(marker) as f:
                text = f.read().strip()
            # An empty marker was written by the first version, which logged exactly ``first``.
            logged = set(json.loads(text)) if text else first
        row = {k: v for k, v in metrics.items() if k not in logged}
        if row:
            row["rl_step"] = int(n)
            rows.append((d, row, sorted(metrics)))
    return sorted(rows, key=lambda r: r[1]["rl_step"])


def log_pending(wb, run_dir, log=print):
    """Log every pending validation to the wandb run ``wb``; returns how many were logged."""
    done = 0
    for d, row, names in pending_rows(run_dir):
        wb.log(row)
        with open(os.path.join(d, MARKER + ".tmp"), "w") as f:
            json.dump(names, f)
        os.replace(os.path.join(d, MARKER + ".tmp"), os.path.join(d, MARKER))
        log(f"validation of step {row['rl_step']} logged to the training wandb run ({len(row) - 1} metrics)")
        done += 1
    return done


def main(run_dir, run_name, project):
    if not pending_rows(run_dir):
        print("no validation result waits for wandb")
        return
    if os.environ.get("NO_WANDB") or not os.path.exists(KEY_FILE):
        print("no wandb key or NO_WANDB set; nothing logged")
        return
    with open(KEY_FILE) as f:
        os.environ["WANDB_API_KEY"] = f.read().strip()
    import wandb

    wb = wandb.init(entity=os.environ.get("WANDB_TEAM"), project=project, group=run_name, id=run_name,
                    name=run_name, job_type="train", resume="allow", settings=wandb.Settings(silent=True))
    wandb.define_metric("*", step_metric="rl_step")
    log_pending(wb, run_dir)
    wb.finish()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
