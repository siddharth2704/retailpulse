"""Text-to-SQL agent with schema grounding, KPI retrieval and a self-correction loop."""

from __future__ import annotations

from typing import Any

import duckdb

from retailpulse.agents import AgentState, StepOutput, prior_context
from retailpulse.llm import LLMClient, strip_fences
from retailpulse.tools.retriever import KnowledgeBase
from retailpulse.tools.sql_guard import SQLRejected
from retailpulse.tools.warehouse import Warehouse

SYSTEM = """ROLE: sql_analyst
You write ONE DuckDB SELECT query that answers the analyst's question.

Rules:
- Use only the tables and columns in the schema. Join products for category or product names, stores for city, region or format.
- Follow the KPI definitions given; do not invent formulas.
- Resolve relative dates ("last month", "this year", "last 30 days") against the 'today' date stated in the schema. "Last month" means the last full calendar month.
- Return ratios as fractions rounded to 4 decimals (0.2315, not 23.15). Round money to 2 decimals.
- Give every computed column a short snake_case alias.
- For rankings, ORDER BY the metric and LIMIT to what was asked.
- Never SELECT * from daily_sales; aggregate it.
- Tables have different grains: daily_sales is store x SKU x day; store_traffic is store x day; fuel_sales is store x fuel_type x day. Never join them directly. Aggregate each one to a common grain (e.g. per store, or per store and day) in its own CTE, then join the CTEs. A direct join repeats store_traffic rows once per SKU and inflates the denominator.
- Apply a filter or exclusion only when the question asks for it. Exclude stores opened during the period ONLY for like-for-like comparisons; plain totals, rankings and ratios include every store.

Reply with the SQL only, inside a ```sql code fence."""


def _user_prompt(question: str, schema: str, kpis: str, context: str, history: list[dict[str, str]]) -> str:
    parts = [f"SCHEMA\n{schema}", f"KPI DEFINITIONS\n{kpis}", f"CONTEXT FROM EARLIER STEPS\n{context}",
             f"QUESTION\n{question}"]
    for h in history:
        parts.append(f"YOUR PREVIOUS SQL\n{h['sql']}\nIT FAILED WITH\n{h['error']}\nFix it.")
    return "\n\n".join(parts)


def run_sql_agent(state: AgentState, llm: LLMClient, wh: Warehouse, kb: KnowledgeBase,
                  max_retries: int = 2) -> dict[str, Any]:
    question = state["question"]
    kpi_hits = kb.search(question, k=3)
    kpis = "\n\n".join(f"[{h.chunk.cite}]\n{h.chunk.text}" for h in kpi_hits) or "(none matched)"
    history: list[dict[str, str]] = []
    schema = wh.schema_text()

    for attempt in range(1, max_retries + 2):
        raw = llm.ask(SYSTEM, _user_prompt(question, schema, kpis, prior_context(state), history))
        sql = strip_fences(raw)
        try:
            result = wh.run(sql)
        except (SQLRejected, duckdb.Error) as e:
            history.append({"sql": sql, "error": str(e).splitlines()[0][:400]})
            continue
        step: StepOutput = {
            "agent": "sql", "ok": True,
            "evidence": f"SQL:\n{result.sql}\n\nRESULT ({result.row_count} rows):\n{result.to_markdown()}",
            "detail": {"sql": result.sql, "attempts": attempt, "columns": result.columns,
                       "rows": [list(r) for r in result.rows[:200]], "row_count": result.row_count,
                       "errors": history, "kpi_context": [h.chunk.cite for h in kpi_hits]},
        }
        return {"steps": [step]}

    failed: StepOutput = {
        "agent": "sql", "ok": False,
        "evidence": "The SQL agent could not produce a valid query.",
        "detail": {"sql": history[-1]["sql"] if history else "", "attempts": max_retries + 1,
                   "errors": history, "kpi_context": [h.chunk.cite for h in kpi_hits]},
    }
    return {"steps": [failed]}
