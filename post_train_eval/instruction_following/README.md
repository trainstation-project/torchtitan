# IFEval and IFBench for post-trained models

`pte` sends IFEval and IFBench prompts to a vLLM server, saves the raw outputs, and scores them with the official
upstream scorers. These are the commands behind our instruction-following numbers.

| Benchmark | `--bench` | Prompts | Source (pinned) | Headline metric |
|---|---|---|---|---|
| IFEval | `ifeval` | 541 | google-research `instruction_following_eval@e6890f85` | prompt-level strict |
| IFBench | `ifbench` | 300 | `ifbench` package @ `allenai/IFBench@48891866` (= HF `allenai/IFBench_test`) | prompt-level loose |

| Path | Contents |
|---|---|
| `pte/` | the package: `pte serve-cmd`, `pte gen`, `pte score` |
| `configs/models.yaml` | the 7 reference models: pinned revision, vLLM arguments, model-card decoding |
| `configs/local_models.example.yaml` | template for local checkpoints, with the settings of ours |
| `scripts/run_bench.sh` | one benchmark end to end: fresh server, generation, garble gate, scoring |
| `scripts/garble_check.py` | the garble gate (share of corrupted samples) |
| `scripts/check_scorers.py` | checks our scorer wrappers against the official command-line scorers (CPU only) |
| `scripts/fetch_vendor.py` | fetches the upstream scorer files listed in `vendor/MANIFEST.json`, checks their sha256 |

Upstream files are fetched, not committed: `instruction_following_eval/` from google-research/google-research at
e6890f85 (Apache 2.0), and `evaluation_lib.py` and `run_eval.py` from allenai/IFBench at 48891866 (Apache 2.0).

## Setup

vLLM is not a dependency of `pte`; run it where `vllm` is on PATH. We used `vllm/vllm-openai-rocm:v0.33.0-rocm72`.

```bash
cd post_train_eval/instruction_following
uv sync
uv run python scripts/fetch_vendor.py   # downloads the upstream scorer files, checks every sha256
export NLTK_DATA=$HOME/nltk_data        # keep it set for scoring; NLTK refuses dirs writable by other accounts
uv run python -m nltk.downloader -d "$NLTK_DATA" punkt_tab punkt stopwords averaged_perceptron_tagger_eng
uv run python scripts/check_scorers.py  # prints "scorer parity: PASS"
# Granite reasoning-parser plugin (granite-4.2-3b and our checkpoints); PTE_PLUGIN_DIR defaults to ./plugins
curl -fsSL --create-dirs -o plugins/granite-4.2-3b@4e9c275e/granite_thinking_parser.py \
    https://huggingface.co/ibm-granite/granite-4.2-3b/resolve/4e9c275e232f10211ec88644d106a1f6a1b60e06/granite_thinking_parser.py
```

## Run

```bash
bash scripts/run_bench.sh qwen3.5-2b ifeval 0 runs    # MODEL_KEY BENCH GPU OUT_DIR
bash scripts/run_bench.sh qwen3.5-2b ifbench 1 runs
```

For a local checkpoint, copy `configs/local_models.example.yaml` to `configs/local_models.yaml`, set `local_path`, and
run its keys (`my-ckpt-think`, `my-ckpt-nothink`); its attention backend exists only on ROCm. The Llama server needs
`HF_TOKEN`. Each run dir (e.g. `runs/qwen3.5-2b/ifeval/seed0_n5_max32768/`) holds `meta.json` (model config, exact
server command, vLLM version, commit, sha256 of local checkpoint files), `server.log`, `generations.jsonl`,
`scores.jsonl` and `summary.json`. Read `metrics.prompt_strict` for IFEval and `metrics.prompt_loose` for IFBench.

## Protocol

| Setting | Value |
|---|---|
| Samples | n = 5 per prompt; the request seed for prompt i is i |
| Output budget | 32,768 tokens for every model; a cut-off answer scores 0 |
| Prompt | one user message in the model's chat template; vLLM's reasoning parser removes the reasoning before scoring |
| Decoding | reference models: each card's setting (`configs/models.yaml`); our checkpoints: T 0.6, top-p 0.95 |
| Server | a fresh vLLM server per run, one model per GPU, `--no-enable-prefix-caching` (added by `pte serve-cmd`) |
| Attention backend | per model in the configs: vLLM's default for reference models, `ROCM_AITER_UNIFIED_ATTN` for our checkpoints |
| Garble gate | pass at <= 0.5% corrupted samples, compared after rounding to one decimal (so < 0.55%). A failing run is moved aside and rerun on a fresh server, up to 3 attempts; a rerun is also accepted if its rate repeats the previous one, \|delta\| <= max(0.5, 0.5 x previous) (1) |
| Statistics | mean over prompts and samples; 95% CI = bootstrap over prompts, then over samples within each prompt |

(1) Our SFT checkpoint's IFBench run was accepted on the repeat rule (0.8%, then 0.7% on a fresh server).

## Reproduced numbers

Every published number below falls inside our 95% CI (largest gap 2.17 points). vLLM 0.33.0 ROCm image on MI355X,
each card's decoding, vLLM's default attention backend. Our checkpoint numbers are in `scripts/skyrl/README.md` (#37).

| Model | IFEval, ours [95% CI] | IFEval (model card) | IFBench, ours [95% CI] | IFBench (model card) |
|---|---|---|---|---|
| Qwen3.5-2B (thinking on) | 78.78 [75.9, 81.6] | 78.6 | 40.07 [35.5, 44.8] | 41.3 |
| Qwen3.5-4B | 88.95 [86.6, 91.2] | 89.8 | 58.87 [54.0, 63.7] | 59.2 |
| Qwen3.5-9B | 89.83 [87.5, 92.1] | 91.5 | 64.53 [59.9, 69.0] | 64.5 |
| Qwen3.5-35B-A3B | 90.24 [87.9, 92.5] | 91.9 | 68.93 [64.5, 73.4] | 70.2 |
| Granite-4.2-3B | 92.90 [91.1, 94.6] | not published | 76.47 [72.3, 80.5] | 74.33 |
| K2-Horizon-3.7B | 81.96 [79.5, 84.4] (2) | 83.6 | 45.53 [41.0, 50.1] | 47.7 |
| Llama-3.2-3B-Instruct | 75.23 [72.5, 77.9] (3) | 77.4 | 26.73 [22.3, 31.5] | not published |

(2) Prompt-level loose, the card's metric. (3) Average of the 4 IFEval metrics (`metrics.avg_of_4`), the card's metric.

## Caveats

- Prefix caching must be off: with it on, long-running servers garbled 9% to 26% of samples after about 400 IFEval
  prompts. The reference runs above predate this rule, but `garble_check.py` finds 0.0% corrupted in all 14 of them.
- Reruns of one checkpoint differed by up to 1.4 points. With 300 prompts, an IFBench paired 95% CI is about +/- 3.6.
- vLLM's memory setting changes long generations. Our checkpoints ran at `--gpu-memory-utilization 0.4`. At the
  default 0.9, with either attention backend, our SFT checkpoint's IFBench answers hit the 32K cap far more often
  (about 10-11% vs 0.1% of samples, repetition loops in the reasoning); the score stayed within noise (48.67 vs 48.33).
- Decoding matters: Granite-4.2-3B scores 26.9 on IFBench at T 0.6 instead of its card's T 1.0 (many samples end in
  reasoning with no answer), and 60.93 at its card's 8,192-token budget (23.5% of answers cut off).
- `ROCM_AITER_UNIFIED_ATTN` fixes slow long-context decoding on MI355X. Against vLLM's default on Qwen3.5-2B, the
  paired differences were IFEval -0.44 [-1.96, +1.04] and IFBench +1.40 [-0.73, +3.47].
- Upstream code is unchanged. We seed the IFEval scorer (keys 1122 and 1129 check a random letter, `langdetect` is
  random), and avoid two stale data copies: HF `google/IFEval` (key 2785) and IFBench's repo file (keys 13 and 19).
