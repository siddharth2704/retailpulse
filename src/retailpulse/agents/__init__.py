"""Agent nodes. Each takes the graph state and returns a partial state update."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

AGENTS = ("sql", "forecast", "knowledge")


class StepOutput(TypedDict, total=False):
    agent: str
    ok: bool
    evidence: str  # text the synthesizer may use; the only source of numbers
    detail: dict[str, Any]


class AgentState(TypedDict, total=False):
    question: str
    plan: list[str]
    route_reason: str
    steps: Annotated[list[StepOutput], operator.add]
    answer: str
    unverified_numbers: list[str]


def prior_context(state: AgentState) -> str:
    parts = [f"[{s['agent']} step]\n{s['evidence']}" for s in state.get("steps", []) if s.get("ok")]
    return "\n\n".join(parts) if parts else "(none)"
