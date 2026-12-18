#!/usr/bin/env bash
# The "harder data" branch the user asked for (12-13) in case RL5's first validation shows little
# gain, from start to finish without anybody watching, so that the node never idles in between:
#   1. add RL5's rollout outcomes to rl/own_policy_outcomes.jsonl
#   2. screen the pool problems our policy has never answered, with the start policy (screen.sh)
#   3. build the hard pool (build_hard_pool.py)
#   4. start RL6 from MB3 step 4800 on it, with RL5's settings, and its keep_running.sh
# Start it only after RL5's driver has ended (touch <RL5 run>/STOP and wait):
#   cd /mnt/shared/shuo/rl/grpo && nohup ./hard_branch.sh >> /mnt/shared/shuo/logs/rl/hard_branch.log 2>&1 &
# Rerunning continues: finished parts are skipped.
set -uo pipefail
G=/mnt/shared/shuo/rl/grpo
RL=/mnt/shared/shuo/rl
PY=/mnt/shared/shuo/sft/.venv/bin/python
RL5=$G/runs/granite41-3b-RL5-math-grpo-mb3-g16-p16-own959
LIST=$RL/screen_unseen_2917.jsonl
SCREEN=$RL/screen_mb3_step4800
POOL_OUT=$RL/math_rl_set_own_hard.jsonl
MAX_RATE=${MAX_RATE:-0.6}   # the user, 12-13: harder still, a threshold of 60% or 50%
MIN_POOL=${MIN_POOL:-200}
say() { echo "=== $(date -u +%FT%TZ) $* ==="; }
cd "$G" || exit 1

exec 8>"$RL/hard_branch.lock"
flock -n 8 || { echo "another hard_branch.sh is running"; exit 1; }

say "1. RL5's rollout outcomes -> own_policy_outcomes.jsonl"
"$PY" -I - "$RL5" "$RL/own_policy_outcomes.jsonl" <<'EOF' || { say "step 1 failed"; exit 1; }
import glob, json, os, sys
run_dir, path = sys.argv[1], sys.argv[2]
keep = [line for line in open(path) if json.loads(line)["run"] != "RL5"]
new = []
steps = sorted(glob.glob(run_dir + "/rollouts/step-*/groups_all.jsonl"), key=lambda p: int(p.split("step-")[1].split("/")[0]))
for f in steps:
    for line in open(f):
        g = json.loads(line)
        new.append(json.dumps({"run": "RL5", "rollout_dir": f.split("/")[-2], "problem_id": g["problem_id"],
                               "rewards": g["rewards"], "lengths": g["lengths"], "finish": g["finish"]}) + "\n")
with open(path + ".tmp", "w") as out:
    out.writelines(keep + new)
os.replace(path + ".tmp", path)
print(f"{len(keep)} lines kept, {len(new)} groups of RL5 from {len(steps)} steps")
EOF

if [[ ! -f $SCREEN/DONE ]]; then
  say "2. screening"
  LIST=$LIST OUT=$SCREEN SCREEN_ARGS="--max-rate $MAX_RATE" ./screen.sh 8>&- || { say "screening failed; needs a look"; exit 1; }
fi
[[ -f $SCREEN/DONE ]] || { say "no $SCREEN/DONE; needs a look"; exit 1; }

say "3. hard pool"
"$PY" -I build_hard_pool.py --out "$POOL_OUT" --max-rate "$MAX_RATE" --outcomes "$SCREEN/outcomes.jsonl" || { say "build failed"; exit 1; }
n=$(wc -l <"$POOL_OUT")
(( n >= MIN_POOL )) || { say "only $n problems in the hard pool (fewer than $MIN_POOL); RL6 not started, needs a look"; exit 1; }

RUN_NAME=granite41-3b-RL6-math-grpo-mb3-g16-p16-hard$n
RUN_DIR=$G/runs/$RUN_NAME
LOG=/mnt/shared/shuo/logs/rl/$RUN_NAME.log
say "4. RL6: $RUN_NAME"
for d in /proc/[0-9]*; do
  [[ $(tr '\0' ' ' <"$d/cmdline" 2>/dev/null) == "bash ./run_grpo.sh " ]] && { say "a GRPO driver is alive (pid ${d#/proc/}); RL6 not started"; exit 1; }
done
if [[ ! -f $RUN_DIR/config.env ]]; then
  # The policy before any step is MB3 step 4800: its validation is the run's step-0 row.
  mkdir -p "$RUN_DIR/eval/step-0"
  cp -r "$RL5/eval/step-0/aime25" "$RL5/eval/step-0/aime26" "$RL5/eval/step-0/wandb_metrics.json" \
    "$RL5/eval/step-0/SOURCE.txt" "$RUN_DIR/eval/step-0/" || { say "could not copy the step-0 validation"; exit 1; }
  echo "=== $(date -u +%FT%TZ) RL6: GRPO from MB3 step 4800 (step 0) on the hard pool $POOL_OUT ($n problems our policy gets right at least once and in at most ${MAX_RATE} of its finished answers); settings as RL5: 16 problems x 16 answers per step, one update per step, cap 1000 steps, validation every 22 steps ===" >>"$LOG"
fi
RUN_NAME=$RUN_NAME TOTAL_STEPS=1000 EVAL_EVERY=22 SAVE_EVERY=4 GROUP_SIZE=16 TARGET_GROUPS=16 MAX_GROUPS=16 \
  MB_PROMPTS=16 P_INIT=0.7 POOL=$POOL_OUT nohup ./run_grpo.sh >>"$LOG" 2>&1 8>&- &
sleep 45
nohup ./keep_running.sh "$RUN_NAME" >>/mnt/shared/shuo/logs/rl/keep_running.log 2>&1 8>&- &
cat >>/mnt/shared/shuo/PROGRESS.md <<EOF

### $(date -u +"%Y-%m-%d %H:%M UTC") - RL6 started on the hard pool (written by rl/grpo/hard_branch.sh)

- Screen of the 2,917 pool problems without own-policy outcomes finished: \`rl/screen_mb3_step4800/outcomes.jsonl\`.
- Hard pool \`rl/math_rl_set_own_hard.jsonl\`: $n problems (stats in \`rl/math_rl_set_own_hard_stats.json\`).
- RL6 \`$RUN_NAME\` started from MB3 step 4800 with RL5's settings (16 x 16, one update per step, lr 1e-6, cap 1,000 steps, validation every 22 steps); \`keep_running.sh\` watches it. Log: \`logs/rl/$RUN_NAME.log\`.
EOF
say "RL6 started; hard_branch.sh ends"
