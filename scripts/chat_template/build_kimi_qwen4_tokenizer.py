# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Write the kimi-k3-d1 tokenizer with Qwen4's control tokens named.

    python scripts/chat_template/build_kimi_qwen4_tokenizer.py <kimi-k3-d1 folder> <out folder>

See torchtitan/components/chat_template/kimi_qwen4.py for the ids.
"""

import argparse

from torchtitan.components.chat_template import write_kimi_qwen4_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src_dir", help="trainstation-project/kimi-k3-d1 snapshot")
    parser.add_argument("out_dir")
    args = parser.parse_args()
    write_kimi_qwen4_tokenizer(args.src_dir, args.out_dir)
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
