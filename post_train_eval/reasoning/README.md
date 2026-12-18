# Reasoning evaluation: AIME and LiveCodeBench

Generation-based evals against a vLLM OpenAI-compatible server: the model gets
a prompt and its text answer is graded. A shared runner does the sampling,
grading bookkeeping, aggregation and model sweeps (`eval/`); each
benchmark is one file in `benchmarks/`.

| Benchmark | Problems | Metric | File |
| --- | --- | --- | --- |
| `aime25`, `aime26` | 30 each | exact integer match on the last `\boxed{}` | `benchmarks/aime.py` |
| `lcb_v6` and three other slices of release_v6 | 131 to 1055 | pass@1 on public + private tests | `benchmarks/livecodebench.py` |

## Quick start

```bash
cd post_train_eval/reasoning
uv sync                              # the client's own environment (no torch)
uv run python -m eval prepare        # download datasets, build the code sandbox

# A. the reference models of eval/models.py: one GPU each, 5 runs, their own presets
scripts/run_sweep.sh                             # all of them, in the background
scripts/run_sweep.sh --models granite-4.2-3b     # or a subset
.venv/bin/python -m eval status      # progress
.venv/bin/python -m eval report      # ours vs. the published scores

# B. any other model: a Hub repo or a local directory in Hugging Face format
NAME=my-model MAX_MODEL_LEN=131072 scripts/serve_vllm.sh /path/to/model
scripts/run_eval.sh --benchmarks aime25,aime26,lcb_v6 --model my-model \
    --num-samples 5 --temperature 1.0 --top-p 0.95
tail -f logs/eval_latest.log         # the client runs in the background
scripts/serve_vllm.sh stop
.venv/bin/python -m eval summary     # pass@1 and std of everything under eval_runs/
```

`serve_vllm.sh` uses all 8 GPUs as 8 replicas (`TP=1 DP=8`), a 65536-token
context unless `MAX_MODEL_LEN` is set, and the `qwen3` reasoning parser
(`<think>...</think>`; `REASONING_PARSER=""` for a model without a thinking
block). The reference protocol is 131072 tokens for chat models and 32768 for
base models. For a base model without a chat template serve with
`MAX_MODEL_LEN=32768 REASONING_PARSER=""` and add `--api completions` to
`run_eval.sh`.

Rerunning the same command after a crash or node preemption resumes: finished
benchmarks are skipped and partial ones continue from the samples on disk.

Every (model, benchmark) pair is sampled `--num-samples` times with seeds
`seed + i`. `pass@1` is the mean over problems and samples;
`pass@1_std_over_runs` is the standard deviation of the per-run accuracies.

## Layout

```
benchmarks/           one file per benchmark: where the problems come from, the prompt, the grader
  aime.py
  livecodebench.py
eval/       the shared runner; adding a benchmark does not touch it
  benchmark.py        the interface a benchmark implements: Problem, Benchmark, register()
  cli.py              run / sweep / status / summary / prepare / report / audit
  generate.py         resumable async sampling (chat or raw completion)
  scoring.py          grade stored samples, aggregate into summary.json
  sweep.py            one vLLM server per model per GPU; status, report, audit
  models.py           models under test: repo, revision, serve flags, sampling preset
  sandbox.py          run_tests(): untrusted Python in a chroot, per-job uid, rlimits
  sandbox_harness.py  runs inside the sandbox; mirrors lcb_runner's checker
scripts/              serve_vllm.sh, run_eval.sh, run_sweep.sh
```

Locations, all overridable:

| What | Default | Override |
| --- | --- | --- |
| Outputs (traces, scores) | `eval_runs/` | `EVAL_OUTPUT` or `--output-root` |
| Logs | `logs/` | `EVAL_LOGS` (`LOG_DIR` for the two single-model scripts) |
| Datasets and weights | the Hugging Face cache | `HF_HOME` |
| Code sandbox | `/tmp/eval-sandbox` | `EVAL_SANDBOX` |
| vLLM binary of the sweep | `/usr/local/bin/vllm` | `VLLM_BIN` |

On a preemptible node point the first three at a persistent disk. Gated repos
(Llama 3.2) are skipped by the sweep unless `HF_TOKEN` is set or the token is
in `~/.hf_token` (`HF_TOKEN_PATH`; keep tokens off shared disks).

## Outputs (traces)

`<output root>/<model>/<benchmark>/`

- `config.json` -- model, API, sampling parameters, counts.
- `samples.jsonl` -- one line per (problem, run): the exact prompt, the visible
  answer (`content`), the reasoning trace (`reasoning`), finish reason, seed,
  token counts, latency.
- `scores.jsonl` -- one line per sample: pass/fail plus what the benchmark's
  grader returns (extracted answer, failure kind).
- `summary.json` -- aggregate metrics.

`run --score-only` with the arguments of the original run grades the samples
already on disk without a server; samples that have a score are skipped.
`audit` scans stored traces for things that would make a score wrong or
misleading (duplicates, request errors, truncated-yet-passed, answers without
`\boxed{}` or code block, looping output) and changes nothing.

## Adding a benchmark

Add one file, `benchmarks/<name>.py`. Nothing else has to be edited: every
file in `benchmarks/` is imported at startup.

```python
from eval.benchmark import Benchmark, Problem, register


class MyBenchmark(Benchmark):
    def load(self) -> list[Problem]:
        # messages: chat form; completion_prompt: plain-text form for base models
        return [Problem(problem_id="1", messages=[{"role": "user", "content": "2+2?"}],
                        reference="4", completion_prompt="Q: 2+2?\nA:")]

    def grade(self, response: str, problem: Problem) -> dict:
        # response is the final answer only; the reasoning trace is already removed
        return {"passed": response.strip() == problem.reference}


register(MyBenchmark("my_benchmark", "what it is", num_samples=5))
```

Sampling, resume, truncation handling, per-run statistics, sweeps and the
status/report/audit tables then work for it unchanged. Add a section below
with the source, the prompt and every choice that moves the score. `sweep` and
`report` default to `aime25,aime26,lcb_v6`, so name a new benchmark with
`--benchmarks`.

What other kinds of benchmark need on top of that:

| Kind | What to write |
| --- | --- |
| Multiple choice, numeric or short-text answers | nothing more: `load` and `grade` (about 30 lines) |
| Partial credit, rubrics | `grade` also returns `"score"` in [0, 1]; `pass@1` is then the mean score |
| Code with input/output tests | `uses_sandbox = True`; `grade` calls `eval.sandbox.run_tests(code, testtype="stdin", ...)` or `"functional"`, as `livecodebench.py` does |
| Code with assert tests (HumanEval or MBPP style) | the same with `testtype="exit_code"`: the solution followed by its asserts must exit with status 0 |
| Graded by a judge model | call the judge from `grade` and return its verdict; no shipped benchmark does this yet |

Further optional hooks: `summarize` (extra fields for `summary.json`), `audit`
(extra checks) and `official_scores` (published numbers shown by `report`).

Limits: one request per sample, text in, text out. The sandbox runs Python
only. Multi-turn conversations and agents acting in an environment do not fit
this runner.

## Benchmarks

### AIME 2025 and 2026 (`aime25`, `aime26`)

Source: `MathArena/aime_2025` and `MathArena/aime_2026`, 30 problems each
(parts I and II); every answer is an integer from 0 to 999.

- **Prompt.** Chat models get one user message and no system prompt: the
  problem, a newline, then `Please reason step by step, and put your final
  answer within \boxed{}.` Base models continue `Problem:\n<problem>\n<same
  instruction>\n\nSolution:\n` and stop at the next `\n\nProblem:`.
- **Grading.** The answer is the content of the last `\boxed{...}` (or
  `\fbox{...}`) of the final answer text; none means wrong. Both sides are
  normalized to an integer where possible (`\text{}`, `\mathrm{}`, `$`, spaces,
  thousands separators, a degree sign, a trailing period, leading zeros and
  `\frac{n}{1}` are accepted). If either side is not an integer the strings
  must match exactly, so `\boxed{\textbf{(A) } 70}` is wrong.
- **Extra metric.** `maj@k`: the majority vote over the k samples of a problem,
  counting only integer answers.

### LiveCodeBench code generation (`lcb_v6`, ...)

Source: `livecodebench/code_generation_lite`, files `test.jsonl` and
`test2.jsonl` to `test6.jsonl` (their union is release_v6).

| Name | Contest dates | Problems | Prompt |
| --- | --- | --- | --- |
| `lcb_v6` | 2025-02-01 .. 2025-05-01 | 131 | official |
| `lcb_v6_2408_2505` | 2024-08-01 .. 2025-05-01 | 454 | official |
| `lcb_v6_2408_2505_nemo` | 2024-08-01 .. 2025-05-01 | 454 | NeMo-Skills (chat models only; prompt ablation) |
| `lcb_v6_full` | everything up to 2025-05-01 | 1055 | official |

- **Prompt.** Official: the generic chat prompt of the LiveCodeBench runner
  (`lcb_runner/prompts/code_generation.py`). NeMo-Skills: the prompt of
  `nemo_skills/dataset/livecodebench`, the harness behind the Granite
  model-card numbers. Base models: the official system text and question, then
  an opened python code fence (pre-filled with the starter code for
  LeetCode-style problems, minus its trailing indentation), stopping at the
  closing fence. The chat prompt's `# YOUR CODE HERE` example block is left out
  because base models copy it verbatim (60% of Granite 4.1 base samples did).
- **Grading** follows `lcb_runner`: the last fenced code block (python-tagged
  ones preferred) runs on the public and private tests in the sandbox, 6 s per
  test, stopping at the first failing test, the whole job capped at
  `min(300, 6 * tests + 10)` seconds. stdin problems: line-wise comparison with
  a Decimal fallback. Functional (LeetCode-style) problems: `==` on the parsed
  JSON values. The time limit makes grading slightly load-dependent: a
  solution that needs close to 6 s on a test can pass on an idle machine and
  time out under 48 parallel graders. In repeated regrades of 3,930 stored
  samples at most one verdict changed per pass, always on the same problem.
- **Extra fields.** `scores.jsonl` records the failure kind (`wrong_answer`,
  `timeout`, `runtime_error`, `compile_error`, `no_code`, `truncated`, ...);
  `summary.json` adds `pass@1_by_difficulty` and the count of each outcome.

## Reference results

`scripts/run_sweep.sh`: 5 samples per problem, seeds 0-4, sampling presets of
`models.py`, context 131072 for chat models and 32768 for base models (8192
for the K2 pretraining checkpoint). Cells are `pass@1 +- std over the 5 runs
(share of samples that hit the context limit)`. AIME has 30 problems, so one
problem is 3.3 points and differences under about 5 points between two runs
are not reliable.

| Model | `aime25` | `aime26` | `lcb_v6` |
| --- | --- | --- | --- |
| `qwen3.5-9b` | 90.0 +- 2.1 (0%) | 88.7 +- 1.6 (0%) | 66.9 +- 3.6 (5%) |
| `qwen3.5-4b` | 88.0 +- 1.6 (0%) | 85.3 +- 2.7 (0%) | 55.7 +- 1.1 (8%) |
| `k2-horizon-3.7b-post` | 82.7 +- 3.9 (5%) | 83.3 +- 7.3 (2%) | 59.4 +- 2.6 (2%) |
| `granite-4.2-3b` | 80.7 +- 3.9 (0%) | 78.0 +- 4.5 (0%) | 59.5 +- 2.9 (0%) |
| `qwen3.5-2b` | 41.3 +- 1.6 (40%) | 32.7 +- 5.3 (55%) | 15.9 +- 0.9 (71%) |
| `k2-horizon-3.7b-pretrain` | 2.0 +- 2.7 (81%) | 4.7 +- 1.6 (85%) | 16.6 +- 0.6 (17%) |
| `llama-3.2-3b-instruct` | 0.7 +- 1.3 (15%) | 0.7 +- 1.3 (23%) | 9.9 +- 0.0 (0%) |
| `granite-4.1-3b-base` | 0.0 +- 0.0 (57%) | 0.7 +- 1.3 (40%) | 18.9 +- 0.6 (4%) |
| `llama-3.2-3b-base` | 0.0 +- 0.0 (37%) | 0.0 +- 0.0 (57%) | 3.5 +- 1.2 (5%) |

Numbers published by the model authors, whose harness, problem window and
sampling differ from this one in places: `k2-horizon-3.7b-post` 89.2 / 90.8 /
64.5, `granite-4.2-3b` 78.33 / - / 69.71, `qwen3.5-9b` - / - / 65.6,
`qwen3.5-4b` - / - / 55.8.

Other LiveCodeBench slices, `granite-4.2-3b`: `lcb_v6_2408_2505` 63.6 +- 0.9
(5 runs), `lcb_v6_2408_2505_nemo` 54.1 +- 0.1 (2 runs), `lcb_v6_full` 76.3
(1 run). `k2-horizon-3.7b-post` on `lcb_v6_full`: 65.7 (1 run).

## Choices worth knowing about

- **Context.** `--max-model-len` is 131072 for chat (reasoning) models, 32768
  for base models and 8192 for the K2 pretraining checkpoint (trained at 8K).
  The output budget is whatever context is left after the prompt. A chat
  response that hits the limit counts as wrong, whatever it contains. A first
  pass at 32768 for everything cut off 22-88% of AIME 2025 samples of the
  reasoning models inside the reasoning trace, which is why the window was
  raised. The served context length is stored in `config.json` and a run
  directory cannot be resumed against a server with a different one.
- **Sampling.** Presets are in `models.py`. Parameters not listed there are not
  sent, and servers use `--generation-config vllm`, so the model's
  `generation_config.json` never silently changes sampling.
- **Greedy models.** Temperature-0 models are still run 5 times for a uniform
  protocol; the runs are near-identical, so their std is not informative.
- **Base models.** There is no chat template, so each benchmark also provides a
  plain-text prompt with stop strings. Zero-shot; no few-shot examples.
- **Only the final answer is graded.** With a reasoning parser the trace is in
  `reasoning`; otherwise everything up to `</think>` is dropped.
- **Sandbox.** Model code runs in a chroot holding only the CPython stdlib,
  under a throwaway uid with CPU, memory, process and file-size limits. It
  cannot see the host filesystem. It needs root with `CAP_SYS_CHROOT` and
  `CAP_SETUID` and CPython 3.12 at `/usr/bin/python3.12`. Network is not
  isolated (the pod has no network namespaces). In functional mode the
  solution shares a process with the checker, so code that deliberately
  inspects interpreter frames could forge a pass; ordinary printed output
  cannot. Code grading is serialized across processes with a file lock so that
  concurrent graders cannot cause timeouts for each other.
- **Request errors.** A request the server rejects with HTTP 400 (usually a
  prompt longer than the context) is stored with `finish_reason:
  "request_error"` and counts as wrong. Resume skips it; delete those lines
  from `samples.jsonl` to retry.
