# Copyright (c) 2026, trainstation team

"""Tests for the row filters and rejected-turn masking of ``scripts/gpt_trainstation/phase3/tokenize_traces.py``."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[5] / "scripts" / "gpt_trainstation" / "phase3"
    ),
)
import tokenize_traces as tt  # noqa: E402


class _ByteTokenizer:
    """Stands in for kimi-k3-d1: one id per UTF-8 byte."""

    def encode(self, text: str, allow_special_tokens: bool = True) -> list[int]:
        return list(text.encode())


def _call(i, command="ls"):
    return [
        {
            "id": f"c{i}",
            "type": "function",
            "function": {"name": "bash", "arguments": {"command": command}},
        }
    ]


def _rollout(
    trial="t0", reject_second=False, identity=False, turns=3, reject_all=False
):
    messages = [
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": "Do the task."},
    ]
    for i in range(turns):
        text = "I am Qwen." if identity and i == 0 else f"step {i}"
        messages.append(
            {
                "role": "assistant",
                "content": text,
                "reasoning_content": f"think {i}",
                "tool_calls": _call(i),
            }
        )
        out = (
            "Tool call error:\n\n<error>\nNo tool calls found"
            if reject_all or (reject_second and i == 1)
            else '{"returncode": 0}'
        )
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": out})
    return {"trial_name": trial, "reward": 1.0, "messages": messages}


def _args(**kw):
    base = dict(
        outcomes="all",
        drop_verifier_access=False,
        min_assistant_turns=1,
        drop_identity=False,
        mask_rejected_turns=False,
        max_tokens=None,
        tools=None,
        reasoning_effort="high",
    )
    return SimpleNamespace(**{**base, **kw})


def _runs(mask):
    return sum(1 for i, m in enumerate(mask) if m and (i == 0 or not mask[i - 1]))


def test_rejected_turns_and_mask():
    r = _rollout(reject_second=True)
    assert tt.rejected_turns(r["messages"]) == [1]
    assert tt.mask_turns([0, 1, 1, 0, 1, 0, 1, 1], [1], 3) == [0, 1, 1, 0, 0, 0, 1, 1]
    with pytest.raises(ValueError):
        tt.mask_turns([0, 1, 1, 0, 1], [0], 3)


def test_masking_zeroes_only_the_rejected_turn():
    rows, _ = tt.tokenize_records(
        [_rollout(reject_second=True)], _ByteTokenizer(), _args()
    )
    ((ids, mask),) = rows
    rows, counts = tt.tokenize_records(
        [_rollout(reject_second=True)],
        _ByteTokenizer(),
        _args(mask_rejected_turns=True),
    )
    ((ids2, mask2),) = rows
    assert ids2 == ids and _runs(mask) == 3 and _runs(mask2) == 2
    assert counts["rejected turns masked"] == 1 and counts["loss tokens masked"] == sum(
        mask
    ) - sum(mask2)
    rows, counts = tt.tokenize_records(
        [_rollout()], _ByteTokenizer(), _args(mask_rejected_turns=True)
    )
    assert _runs(rows[0][1]) == 3 and "rejected turns masked" not in counts


def test_every_turn_rejected_is_dropped():
    rows, counts = tt.tokenize_records(
        [_rollout("a", reject_all=True), _rollout("b")],
        _ByteTokenizer(),
        _args(mask_rejected_turns=True),
    )
    assert len(rows) == 1 and _runs(rows[0][1]) == 3
    assert counts["skipped: every assistant turn rejected"] == 1
    assert "rejected turns masked" not in counts


def test_row_filters():
    records = [
        _rollout("a"),
        _rollout("b", turns=1),
        _rollout("c", identity=True),
        _rollout("d"),
    ]
    rows, counts = tt.tokenize_records(
        records,
        _ByteTokenizer(),
        _args(min_assistant_turns=2, drop_identity=True),
        drop_ids=frozenset({"d"}),
    )
    assert len(rows) == 1
    assert counts["skipped: --drop-ids"] == 1
    assert counts["skipped: fewer than 2 assistant turns"] == 1
    assert counts["skipped: identity"] == 1


def test_identity_is_first_person():
    task = [
        {
            "role": "assistant",
            "content": 'The prompt "You are Qwen, created by Alibaba Cloud" has 11 tokens.',
        }
    ]
    assert not tt.has_identity_claim(task)
    assert tt.has_identity_claim(
        [{"role": "assistant", "content": "x", "reasoning_content": "I'm Qwen, so no."}]
    )


@pytest.mark.parametrize(
    "text",
    [
        "I am the Qwen LLM.",
        "I function as Qwen here.",
        "As Claude Code, I edit files.",
        "I should act as Claude Code.",
        "I must maintain the specified assistant identity.",
        "Keep the assistant's identity and go on.",
    ],
)
def test_identity_claims_and_recited_instruction(text):
    assert tt.has_identity_claim([{"role": "assistant", "content": text}])
    assert tt.has_identity_claim(
        [{"role": "assistant", "content": "x", "reasoning_content": text}]
    )
    assert not tt.has_identity_claim([{"role": "user", "content": text}])


def test_identity_keeps_other_mentions():
    for text in (
        "The repo wraps Claude Code hooks; the assistant sets the identity file.",
        "Qwen is the model under test.",
    ):
        assert not tt.has_identity_claim([{"role": "assistant", "content": text}])
