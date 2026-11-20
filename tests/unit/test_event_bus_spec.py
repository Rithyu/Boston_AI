"""Rule 2 at the topology level: no fast-loop producer can be given a blocking channel."""

from __future__ import annotations

from pathlib import Path

import pytest

from infrastructure.event_bus import CHANNELS, NON_BLOCKING, ChannelPolicyError, ChannelSpec, OverflowPolicy
from models.events import AgentName, LoopSide

FAST_AGENTS = {AgentName.PERCEPTION, AgentName.TRIGGER, AgentName.VIDEO_MANAGER}
ROOT = Path(__file__).resolve().parents[2]


def test_fast_producer_with_block_policy_is_refused():
    with pytest.raises(ChannelPolicyError):
        ChannelSpec("x", "SceneState", (AgentName.PERCEPTION,), LoopSide.FAST, (AgentName.TRIGGER,), 8,
                    OverflowPolicy.BLOCK)


def test_queues_are_bounded():
    with pytest.raises(ChannelPolicyError):
        ChannelSpec("x", "T", (AgentName.ROUTER,), LoopSide.SLOW, (AgentName.MEMORY,), 0, OverflowPolicy.BLOCK)


def test_every_channel_with_a_fast_producer_is_non_blocking():
    for spec in CHANNELS:
        if FAST_AGENTS & set(spec.producers):
            assert spec.producer_side is LoopSide.FAST, spec.name
            assert spec.policy in NON_BLOCKING, spec.name


def test_channel_names_unique_and_documented():
    names = [c.name for c in CHANNELS]
    assert len(names) == len(set(names))
    arch = (ROOT / "docs/ARCHITECTURE.md").read_text(encoding="utf-8")
    for spec in CHANNELS:
        row = next((line for line in arch.splitlines() if line.startswith(f"| `{spec.name}`")), None)
        assert row is not None, f"{spec.name} missing from ARCHITECTURE.md channel table"
        assert f"| {spec.capacity} |" in row and spec.policy.value in row, f"{spec.name} row out of date"
