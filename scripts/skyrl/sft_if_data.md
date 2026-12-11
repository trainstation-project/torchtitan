# IF SFT data

How the training data of `sft_if_granite4p1_3b.sh` was built. It is the private HF dataset
`trainstation-project/if-sft-v2` at revision `db3d5cc8f6b884a8c36a2622ea78ddf3bfbf7191`:

| File | Contents |
|---|---|
| `pretokenized/data.parquet` | 620,288 rows in mix order (SkyRL reshuffles every epoch with `seed`), 374,761,965 loss tokens: `input_ids` and `loss_mask`, made with the tokenizer and chat template from `make_model_dir.sh`, loss on the last assistant turn only |
| `pretokenized/holdout_control.parquet` | 1,000 held-out control rows, for the eval loss only |
| `text/<subset>.jsonl` | The same rows as text (`messages`, `reasoning`, `thinking`, source and license), to mix with other domains |

sha256: `data.parquet` `cf644cc89811ad2691f5ff9d4a657f36145598b36beef3d30be1aaf5d065138e`,
`holdout_control.parquet` `c0f88c9799ca1f412b0236f1cf03887290499954ef7e96975aa67610b2dca8ee`.

To render a text row as we did: put `reasoning` (if any) on the last assistant message as
`reasoning_content`, set `enable_thinking` to whether `reasoning` is non-null, and train on
`template(messages)[len(template(messages[:-1], add_generation_prompt=True)):]`, up to and including the
final `<|im_end|>`. Done in `text/mix_order.tsv` order with `MODEL_DIR`'s template, this rebuilds
`data.parquet` row for row.

Subset names: `rs_` subsets are our own teacher traces, kept by rejection sampling (steps 3 to 5).
`_nr` subsets have their source reasoning removed and train with thinking off.

The builder code is not in this repo. Re-running its last step (step 8) on the stored subsets gives a
byte-identical `data.parquet`. Steps 1 to 7 are not verified to replay bit for bit: teacher sampling is
not deterministic, and some subsets were built by earlier versions of the builder.

## 1. Sources
| Subset | HF id @ revision | Rows used |
|---|---|---|
| tulu_persona_if | `allenai/tulu-3-sft-personas-instruction-following` @ `fe0c7d35` | all |
| dolci_instruct_precise_if | `allenai/Dolci-Instruct-SFT` @ `bd3c8f3a` | `Dolci Instruct Precise IF` |
| dolci_think_persona_if_nr | `allenai/Dolci-Think-SFT-7B` @ `83f618e2` | persona precise-IF rows |
| nemotron_v3_if_nr | `nvidia/Nemotron-SFT-Instruction-Following-Chat-v3` @ `be3b3e04` | all |
| txt360_{low,medium,high}_nr | `IFM/TxT360-3efforts` @ `bfc4a082` | instructions with constraints |
| control_think, control_instruct | Dolci-Think-SFT-7B, Dolci-Instruct-SFT (same revisions) | 10,000 / 50,000 sampled non-IF rows |
| rs_gptoss_think, rs_gptoss_think_2nd | prompts `allenai/IF_multi_constraints_upto5` @ `2e3a7740`; teacher `openai/gpt-oss-120b` @ `b5c939de` | our traces |

## 2. Open subsets and control
- Each row is normalized and split into one example per trained assistant turn. Dropped: malformed rows
  (Hermes JSON mode, unexpected system prompts, foreign chat-template tokens, empty answers, think tags
  in answers), identity strings, repetition loops, contaminated rows (step 6), rows over 16,384 tokens
  (never truncated) and exact duplicates. Then shuffled (seed 20261206).
- Control: Dolci rows without the IF labels (and, in Dolci-Instruct, without the identity and tool-use
  labels), minus rows that match an RLVR-IFeval or IF_multi prompt (8,289 in Dolci-Think). The last 500
  rows of each control pool are held out.

## 3. Trace prompts
- Source A: 56,755 of 95,373 IF_multi requests. Drops include constraint-set conflicts, IFBench test
  constraint types and their near-duplicates (6,933), dev-set overlap (518) and IFEval/IFBench
  contamination (8).
- Source B: the same base prompts, each with a freshly sampled IFEvalG constraint set (1 to 5).
- 113,510 prompts in total.

## 4. Teacher generation (not deterministic)
`openai/gpt-oss-120b` on vLLM 0.33.0, reasoning effort medium, 4 samples per prompt, temperature 1.0,
top-p 1.0, at most 16,384 tokens: 454,040 samples.

## 5. Verification and selection
- A sample passes if it is well formed, passes all its constraints under open-instruct's IFEvalG
  verifiers (final answer only), passes stricter checks (palindromes, exact word and section counts) and
  hygiene filters, and has at most 4,096 Granite tokens of reasoning: 255,510 samples.
- `rs_gptoss_think`: the shortest passing sample per prompt (81,574 prompts, 71.9%).
- `rs_gptoss_think_2nd`: up to 2 distinct passing samples per prompt, picked at random (answer 4-gram
  Jaccard < 0.7, no refusals or garbled samples), excluding the `rs_gptoss_think` pick.

## 6. Decontamination
Against IFEval (541 prompts) and the IFBench test set (300 prompts):

| Check | Rows dropped |
|---|---|
| Every row, user and system text: exact, normalized or contained match (>= 50 chars); IFEval first-sentence 8-gram >= 0.9; IFBench 13-gram >= 0.5; IFBench base-prompt 8-gram >= 0.6; signatures of IFBench's 58 constraint types. On the benchmark prompts themselves it flags 541/541 and 300/300 | 3 |
| Row ids found by earlier scans of public data | 135 |
| 12 ids from a manual audit: an IFBench base-prompt match, paraphrases, near-paraphrases and their siblings | 20 |
| Trace prompts: IFBench test constraint types and their near-duplicates, excluded in step 3 | see step 3 |

Not checked: AIME, LiveCodeBench, AlpacaEval. A later n-gram audit found no AIME or LiveCodeBench
duplicates, and 16 of 805 AlpacaEval prompts present.

## 7. Trace filters
- Every subset: drop rows with constraint gaming, an empty answer, U+FFFD, repetition, mentions of a
  policy or system prompt the input does not have, GPT-OSS Harmony-format leakage, chat-template or
  foreign markers, identity or provenance claims, CJK in the reasoning, or (IF subsets only) a short
  refusal. Row order is kept.
- control_think: its 6,113 rows with thinking are re-rendered with thinking off (loss on the answer only).

## 8. Mix
- B = 9,541,206 loss tokens (the unfiltered tulu subset). A subset with weight w contributes its first
  rows (already shuffled) up to round(w x B) loss tokens; no row repeats.
- Weights: dolci_instruct, dolci_think_persona and nemotron 4 each; each TxT360 subset 1.3333; tulu
  0.99874 (29,879 of its 29,894 rows); rs_gptoss_think 8.41 (76,700 of 76,726) and rs_gptoss_think_2nd
  11.57 (89,652 of 89,675); control: all training rows.
- Concatenated and shuffled (seed 20261206): 620,487 rows, of which the first 620,288 (a multiple of 256)
  are kept.

## 9. Final counts
| Subset | Rows | Loss tokens / epoch | Thinking |
|---|---|---|---|
| rs_gptoss_think | 76,674 | 80,218,412 | yes |
| rs_gptoss_think_2nd | 89,617 | 110,354,712 | yes |
| dolci_instruct_precise_if | 110,904 | 38,153,251 | no |
| dolci_think_persona_if_nr | 100,902 | 38,153,287 | no |
| nemotron_v3_if_nr | 74,232 | 38,152,395 | no |
| txt360_low_nr / medium_nr / high_nr | 20,378 / 22,208 / 39,737 | 12,715,826 / 12,717,550 / 12,718,231 | no |
| tulu_persona_if | 29,865 | 9,526,063 | no |
| control_instruct | 49,257 | 18,698,617 | no |
| control_think | 6,514 | 3,353,621 | no |
| **Total** | **620,288** | **374,761,965** | 166,291 rows |
