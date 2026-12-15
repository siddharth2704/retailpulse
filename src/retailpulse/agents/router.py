"""Supervisor: turns a question into an ordered plan of specialist agents."""

from __future__ import annotations

from retailpulse.agents import AGENTS, AgentState
from retailpulse.llm import LLMClient, parse_json

SYSTEM = """ROLE: router
You are the supervisor of a retail analytics team. Choose which specialists answer the question, in order.

Specialists:
- knowledge: business definitions, KPI formulas, promotion rules, category and store-format guidance. No numbers from data.
- sql: any number that comes from historical data (sales, margin, fuel, traffic, promotions, rankings, comparisons).
- forecast: future demand (units, revenue or fuel litres) for a store, city, region or category.

Planning rules:
- Use the fewest steps. Most questions need one.
- Put knowledge BEFORE sql when the question asks for a KPI by name and also its value, or asks whether data meets a policy or target (the sql step needs the definition or rule).
- Use forecast only for the future. "Last month" or "this year so far" is sql.
- Never use more than 3 steps.

Reply with JSON only: {"plan": ["..."], "reason": "<one sentence>"}"""

_FORECAST_WORDS = ("forecast", "predict", "next week", "next month", "next 7", "next 14", "next 30",
                   "upcoming", "expect", "projection", "will sell")
_KNOWLEDGE_WORDS = ("what is", "define", "definition", "how is", "how do we", "how should", "rule",
                    "policy", "playbook", "guidance", "allowed", "approve", "can we")


def heuristic_plan(question: str) -> list[str]:
    q = question.lower()
    if any(w in q for w in _FORECAST_WORDS):
        return ["forecast"]
    if any(w in q for w in _KNOWLEDGE_WORDS):
        return ["knowledge"]
    return ["sql"]


def clean_plan(raw: object, max_steps: int) -> list[str]:
    if not isinstance(raw, list):
        return []
    plan: list[str] = []
    for item in raw:
        name = str(item).strip().lower()
        if name in AGENTS and name not in plan:
            plan.append(name)
    return plan[:max_steps]


def route(state: AgentState, llm: LLMClient, max_steps: int = 3) -> AgentState:
    question = state["question"]
    try:
        out = parse_json(llm.ask(SYSTEM, f"Question: {question}"))
        plan = clean_plan(out.get("plan"), max_steps)
        reason = str(out.get("reason", ""))
    except Exception as e:  # noqa: BLE001 - any model/parse failure falls back
        plan, reason = [], f"router fallback ({type(e).__name__})"
    if not plan:
        plan = heuristic_plan(question)
        reason = reason or "heuristic fallback"
    return {"plan": plan, "route_reason": reason}
