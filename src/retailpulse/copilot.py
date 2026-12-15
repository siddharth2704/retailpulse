"""Public entry point: RetailPulse().ask("question")."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from retailpulse.config import Settings
from retailpulse.graph import build_graph
from retailpulse.llm import ChatModel, LLMClient, make_chat_model
from retailpulse.tools.retriever import KnowledgeBase
from retailpulse.tools.warehouse import Warehouse
from retailpulse.tracking import track


@dataclass
class Answer:
    question: str
    answer: str
    plan: list[str]
    route_reason: str
    steps: list[dict[str, Any]]
    unverified_numbers: list[str]
    latency_s: float
    llm_calls: int
    input_tokens: int
    output_tokens: int
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def sql_attempts(self) -> int:
        return sum(int(s["detail"].get("attempts", 0)) for s in self.steps if s["agent"] == "sql")


class RetailPulse:
    def __init__(self, settings: Settings | None = None, model: ChatModel | None = None) -> None:
        self.settings = settings or Settings()
        self.llm = LLMClient(model or make_chat_model(self.settings))
        self.wh = Warehouse(self.settings.db_path)
        self.kb = KnowledgeBase(self.settings.knowledge_dir)
        self.graph = build_graph(self.llm, self.wh, self.kb, self.settings.max_sql_retries,
                                 self.settings.max_plan_steps)

    def ask(self, question: str, run_name: str = "ask", nested: bool = False) -> Answer:
        self.llm.reset()
        t0 = time.perf_counter()
        with track(self.settings, run_name, nested=nested) as run:
            state = self.graph.invoke({"question": question, "steps": []})
            ans = Answer(
                question=question, answer=state.get("answer", ""), plan=state.get("plan", []),
                route_reason=state.get("route_reason", ""), steps=state.get("steps", []),
                unverified_numbers=state.get("unverified_numbers", []),
                latency_s=round(time.perf_counter() - t0, 3), llm_calls=self.llm.calls,
                input_tokens=self.llm.input_tokens, output_tokens=self.llm.output_tokens,
            )
            run.params({"question": question, "plan": ",".join(ans.plan), "model": self.settings.llm_model})
            run.metrics({"latency_s": ans.latency_s, "llm_calls": ans.llm_calls,
                         "input_tokens": ans.input_tokens, "output_tokens": ans.output_tokens,
                         "sql_attempts": ans.sql_attempts, "unverified_numbers": len(ans.unverified_numbers),
                         "steps_failed": sum(1 for s in ans.steps if not s.get("ok"))})
            run.text(ans.answer, "answer.md")
            run.json(ans.steps, "steps.json")
        return ans
