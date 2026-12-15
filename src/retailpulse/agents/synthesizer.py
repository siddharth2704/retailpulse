"""Final answer writer plus a numeric grounding check against the evidence."""

from __future__ import annotations

import re
from typing import Any

from retailpulse.agents import AgentState
from retailpulse.llm import LLMClient

SYSTEM = """ROLE: synthesizer
Write the final answer for a retail business user from the evidence below.
- Lead with the direct answer in one sentence, then at most 4 short bullets of supporting detail or a next step.
- Every number you write must appear in the evidence (you may round it or convert a fraction like 0.2315 to 23.2%). Do not compute new numbers.
- If a step failed or evidence is missing, say what could not be answered.
- Do not mention agents, SQL or tools unless asked."""

_NUM = re.compile(r"(?<![A-Za-z#])-?\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> list[float]:
    out: list[float] = []
    for m in _NUM.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            continue
    return out


def unverified_numbers(answer: str, evidence: str) -> list[str]:
    """Numbers in the answer that cannot be traced to the evidence (after rounding or %-conversion)."""
    ev = _numbers(evidence)
    flagged: list[str] = []
    for raw in _NUM.findall(answer):
        try:
            a = float(raw.replace(",", ""))
        except ValueError:
            continue
        if abs(a) <= 31 and a == int(a):  # small integers: ranks, days, counts in the question
            continue
        if 2000 <= a <= 2100 and a == int(a):  # years
            continue
        ok = False
        for e in ev:
            for cand in (e, e * 100, e / 1e3, e / 1e5, e / 1e6, e / 1e7):  # %, thousand, lakh, million, crore
                tol = max(abs(cand) * 0.011, 0.051)
                if abs(a - cand) <= tol:
                    ok = True
                    break
            if ok:
                break
        if not ok:
            flagged.append(raw)
    return flagged


def synthesize(state: AgentState, llm: LLMClient) -> dict[str, Any]:
    steps = state.get("steps", [])
    evidence = "\n\n".join(f"[{s['agent']} step, {'ok' if s.get('ok') else 'FAILED'}]\n{s['evidence']}" for s in steps)
    if len(steps) == 1 and steps[0]["agent"] == "knowledge":
        answer = steps[0]["evidence"]  # already a cited answer; skip an extra LLM call
    else:
        answer = llm.ask(SYSTEM, f"QUESTION\n{state['question']}\n\nEVIDENCE\n{evidence}")
    return {"answer": answer.strip(), "unverified_numbers": unverified_numbers(answer, evidence)}
