"""Rules 1, 2, 10: six separate agent interfaces; fast-loop agents cannot be async."""

from __future__ import annotations

import inspect

import pytest

from agents import base
from models.events import LoopSide

SIX = [base.PerceptionAgent, base.TriggerAgent, base.RouterAgent, base.ReasonerAgent, base.MemoryAgent,
       base.VerifierAgent]


def test_six_distinct_named_agents():
    assert len({a.name for a in SIX}) == 6


@pytest.mark.parametrize("cls", SIX)
def test_interfaces_are_abstract(cls):
    with pytest.raises(TypeError):
        cls()  # type: ignore[abstract]


def test_loop_sides():
    assert base.PerceptionAgent.loop_side is LoopSide.FAST
    assert base.TriggerAgent.loop_side is LoopSide.FAST
    for cls in (base.RouterAgent, base.ReasonerAgent, base.MemoryAgent, base.VerifierAgent):
        assert cls.loop_side is LoopSide.SLOW


def test_fast_interfaces_declare_no_coroutines():
    for cls in (base.PerceptionAgent, base.TriggerAgent, base.TriggerRule):
        for name, fn in inspect.getmembers(cls, inspect.isfunction):
            assert not inspect.iscoroutinefunction(fn), f"{cls.__name__}.{name}"


def test_fast_agent_subclass_with_async_method_is_rejected():
    with pytest.raises(TypeError, match="rule 2"):
        class Bad(base.TriggerAgent):  # noqa: F841
            async def on_scene_state(self, state):  # type: ignore[override]
                return []

    with pytest.raises(TypeError, match="rule 2"):
        class Sneaky(base.PerceptionAgent):  # noqa: F841
            async def _call_vlm(self):
                return None


def test_every_abstract_method_is_documented():
    for cls in SIX:
        for name in cls.__abstractmethods__:
            if name == "status":
                continue
            assert getattr(cls, name).__doc__ or cls.__doc__, f"{cls.__name__}.{name}"
