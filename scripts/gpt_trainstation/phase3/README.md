# Phase 3 midtraining: data and launch

Phase 3 continues the 3.5B `gpt_trainstation` model from the end of Phase 2 at 128K context on chat-format traces:
single-turn reasoning (math, code, instruction following) and agentic traces (SWE and terminal, mini-swe-agent,
Qwen4 teacher). Config: `gpt_trainstation_4b_midtrain_phase3_sft` in
`torchtitan/models/gpt_trainstation/config_registry.py`.

## Pipeline

1. Single-turn sets (`prep_single_turn.sh`): download, filter and convert to chat rows (`convert_single_turn.py`,
   `ocr2_questions.py`), then tokenize with `scripts/data/prepare_qwen4_sft.py`.
2. Agentic traces (`tokenize_traces.py`): `prepare_qwen4_sft.py`'s rendering with a row filter for the
   trainstation-project trace sets (`--outcomes all` keeps failed rollouts too; rows over 128K are dropped).
3. Mix (`make_mix.py`): symlinks each tokenized set into one folder, a chosen number of copies per pass, and
   prints tokens and steps per pass. Agentic sets get 2 copies, single-turn 1, and the run takes 2 passes.
4. Train (`midtrain_phase3.sh`, `midtrain_phase3_4nodes.sh`): `BalancedPackedSFTDataLoader` packs one 128K row
   per GPU and micro-batch; 56 rows (7,340,032 tokens) a step, as in pretraining. `--dataloader.window_steps`
   defaults to the micro-batches per step (7 on 8 GPUs, 2 on 28), so cost balancing only moves rows between the
   GPUs of a step. A relaunch with the same `--dump_folder` resumes from the newest checkpoint, data loader
   included.

The tokenizer is kimi-k3-d1 with digit splitting plus Qwen4's control tokens (`<|im_start|>` 162485,
`<|im_end|>` 162486, `<think>` 162487, `</think>` 162488, `<tool_call>` 162489, `</tool_call>` 162490); rows
whose text contains one of those strings are dropped at tokenization.

## node/

See `LAUNCH.md` for the real 4-node run.


The scripts as run on the MI355X nodes (paths under `/mnt/shared/charlie/phase3`): `env.sh` (venv, tokenizer,
caches), `prepare_single_turn_all.sh`, `tokenize_agentic.sh` (12/21 SWE sets), `tokenize_agentic_1222.sh`
(12/22 sets), `tokenize_rts.sh`, `make_mix_1222.sh`, `run.sh` (one training segment, W&B optional) and
`run_loop.sh` (restarts after a crash).

## 12/22 mix (`mix-p3-1222`)

| set | copies | rows | tokens |
|---|---|---|---|
| math_k4 | 1 | 143,472 | 1.750B |
| nemotron_math_v4 | 1 | 244,045 | 1.813B |
| omr | 1 | 116,492 | 1.184B |
| code_pool4 | 1 | 211,694 | 1.663B |
| ocr2 | 1 | 371,747 | 2.807B |
| rstar_seed | 1 | 103,859 | 0.963B |
| if_sft_v2 | 1 | 619,047 | 0.518B |
| swe-scale-swe | 2 | 61,533 | 1.399B |
| swe-rebench-v2.1 | 2 | 77,552 | 2.014B |
| swe-openswe | 2 | 57,921 | 1.832B |
| swe-openswe-goldeval | 2 | 6,787 | 0.175B |
| swe-v2-extra-py | 2 | 6,453 | 0.243B |
| swe-mimo-code | 2 | 5,811 | 0.190B |
| term-tmax (cleaned) | 2 | 49,630 | 0.557B |
| term-calibforge (cleaned) | 2 | 18,398 | 0.448B |
| term-facet (cleaned) | 2 | 23,224 | 0.474B |
| term-termigen (cleaned) | 2 | 12,781 | 0.166B |

One pass 25.69B tokens (3,501 steps); two passes 51.4B (7,002 steps, the config default). Single-turn 10.70B
unique, agentic 7.49B unique. `mix-p3-1222-rts` adds RTS resolved traces (16,749 rows, 0.317B; 52.7B, 7,174
steps).
