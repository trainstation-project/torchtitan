# Phase 3 midtraining: data and launch

Phase 3 continues the 3.5B `gpt_trainstation` model from the end of Phase 2 at 128K context on chat-format traces:
single-turn reasoning (math, code, instruction following) and agentic traces (SWE and terminal, mini-swe-agent,
Qwen4 teacher). Config: `gpt_trainstation_4b_midtrain_phase3_sft` in
`torchtitan/models/gpt_trainstation/config_registry.py`.

## Pipeline

1. Data (`data_prep_1223/`): one table (`data_prep_1223/sets.tsv`) defines the 21 sets of the launch mix, their
   Hugging Face sources at pinned revisions, filters and copies; `data_prep_1223/build_all.sh` downloads, filters,
   tokenizes and links them into the mix folder. `data_prep_1223/README.md` documents every filter with its counts.
   The tools it calls stay here: `convert_single_turn.py` and `ocr2_questions.py` (single-turn filters),
   `scripts/data/prepare_qwen4_sft.py` (Qwen4 chat rendering and tokenization), `tokenize_traces.py` and
   `verifier_access.py` (agentic rollouts), `last_turn_loss.py` (if_sft_v2) and `make_mix.py` (the mix folder).
2. Train (`midtrain_phase3.sh`, `midtrain_phase3_4nodes.sh`): `BalancedPackedSFTDataLoader` reads
   `<mix>/train/*.parquet` and packs one 128K row per GPU and micro-batch; 56 rows (7,340,032 tokens) a step, as in
   pretraining. The loader's window (`--dataloader.window_steps`, default 0) is the micro-batches of one step (7 on
   8 GPUs, 2 on 28), so cost balancing only moves rows between the GPUs of a step. A relaunch with the same
   `--dump_folder` resumes from the newest checkpoint, data loader included.

The tokenizer is kimi-k3-d1 with digit splitting plus Qwen4's control tokens (`<|im_start|>` 162485,
`<|im_end|>` 162486, `<think>` 162487, `</think>` 162488, `<tool_call>` 162489, `</tool_call>` 162490); rows
whose text contains one of those strings are dropped at tokenization.

## node/

See `LAUNCH.md` for the real 4-node run. The scripts as run on the MI355X nodes (paths under
`/mnt/shared/charlie/phase3`): `env.sh` (venv, tokenizer, caches), `tt_run_phase3.sh` (one node of the 4-node
run), `run.sh` (one single-node training segment, W&B optional), `run_loop.sh` (restarts after a crash) and
`keep_checkpoints.sh` (copies chosen checkpoints out of the rotating folder).
