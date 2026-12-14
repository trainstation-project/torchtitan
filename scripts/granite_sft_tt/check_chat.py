# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU check: the chat processor's token counts against the dataset's n_tokens column."""
import glob, os, sys

import numpy as np, pyarrow.parquet as pq

W = os.environ["SFT_ROOT"] + "/work"
A = f"{W}/assets/granite-4.1-3b-base"
import grain, inspect
from granite_sft.processor import PromptChatProcessor
from torchtitan.components.data.types import DatasetBuildContext
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.experiments.transformers_modeling_backend.tokenizer import (
    HFBackendTokenizer,
)

tok = HFBackendTokenizer(HFBackendTokenizer.Config(), tokenizer_path=A)
print("bos", tok.bos_id, "eos", tok.eos_id)
print("processor init:", inspect.signature(PromptChatProcessor.__init__))
for d in sys.argv[1:]:
    files = sorted(glob.glob(f"{W}/{d}/train-*.parquet"))
    n_all = np.concatenate(
        [pq.read_table(f, columns=["n_tokens"])["n_tokens"].to_numpy() for f in files]
    )
    print(
        d,
        "rows",
        len(n_all),
        "tokens %.3fB" % (n_all.sum() / 1e9),
        "rows > 32768:",
        int((n_all > 32768).sum()),
        "mean",
        int(n_all.mean()),
        "max",
        int(n_all.max()),
    )
    t = pq.read_table(files[0]).slice(0, 300).to_pylist()
    ctx = DatasetBuildContext(
        tokenizer=tok,
        max_context_length=32768,
        num_tokens_per_batch=131072,
        read_options=grain.ReadOptions(),
    )
    proc = PromptChatProcessor(
        PromptChatProcessor.Config(messages_fn=lambda s: s["messages"]), context=ctx
    )
    diffs, sup = [], []
    for row in t:
        s = proc(row, np.random.default_rng(0))
        if s is None:
            continue
        n = len(s.input_ids) + 1
        diffs.append(n - row["n_tokens"])
        sup.append(float((np.asarray(s.labels) != IGNORE_INDEX).mean()))
    print(
        "  processed",
        len(diffs),
        "len - n_tokens: min",
        min(diffs),
        "max",
        max(diffs),
        "supervised fraction %.3f" % np.mean(sup),
    )
    print("  fields:", [f for f in dir(s) if not f.startswith("_")][:12])
