# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Find rollouts whose agent commands read or search for the verifier's files.

Used by ``tokenize_traces.py --drop-verifier-access``. A rollout is flagged when one of its tool-call commands
- names ``/tests`` as an absolute path (Harbor / terminal-bench verifiers live there; ``ls /tests``,
  ``cat /tests/*``, ``bash /tests/test.sh``), not a repository's own ``tests/`` folder;
- names ``/logs/verifier`` (the verifier's output folder);
- searches the filesystem for grading files (``find / -name "*test_patch*"`` or ``"*solution*"``) or names
  SWE-bench's ``FAIL_TO_PASS`` / ``PASS_TO_PASS`` lists.

Precision was checked by reading examples (12/22): on the SWE sets the hits are listings of ``/logs/verifier`` and
searches for ``test_patch``/``solution`` files; on RTS many read ``/tests`` or run the verifier itself. The terminal
sets (tmax, calibforge, facet, termigen) have at most 26 hits each, mostly an agent writing its own
``test_patch_*.py``, so the filter is meant for the SWE sets and RTS.
"""

from __future__ import annotations

import json
import re
from typing import Any

PATTERNS = {
    "tests_dir": re.compile(r"(?:^|[\s;&|(])/tests(?:/|\s|$|\*|\b)"),
    "verifier_logs": re.compile(r"/logs/verifier"),
    "seek_grading": re.compile(
        r"-i?(?:name|path)\s+['\"]?[^'\"\s]*(?:test_patch|solution)"
        r"|FAIL_TO_PASS|PASS_TO_PASS"
    ),
}


def _commands(messages: list[dict[str, Any]]):
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            arguments = (call.get("function") or {}).get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    yield arguments
                    continue
            if isinstance(arguments, dict):
                yield str(arguments.get("command", json.dumps(arguments)))
            elif arguments is not None:
                yield str(arguments)


def verifier_access(messages: list[dict[str, Any]]) -> str | None:
    """The first pattern name a command of the conversation matches, or None."""
    for command in _commands(messages):
        for name, pattern in PATTERNS.items():
            if pattern.search(command):
                return name
    return None
