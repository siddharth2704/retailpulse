"""LangGraph wiring: router -> planned specialist steps (in order) -> synthesizer."""

from __future__ import annotations

from functools import partial
from typing import Any

from langgraph.graph import END, START, StateGraph

from retailpulse.agents import AgentState
from retailpulse.agents.forecast_agent import run_forecast_agent
from retailpulse.agents.knowledge_agent import run_knowledge_agent
from retailpulse.agents.router import route
from retailpulse.agents.sql_agent import run_sql_agent
from retailpulse.agents.synthesizer import synthesize
from retailpulse.llm import LLMClient
from retailpulse.tools.retriever import KnowledgeBase
from retailpulse.tools.warehouse import Warehouse


def next_step(state: AgentState) -> str:
    """Dispatch to the next planned specialist, or to the synthesizer when the plan is done.

    A failed step does not stop the plan; the synthesizer reports what could not be answered.
    """
    done = len(state.get("steps", []))
    plan = state.get("plan", [])
    return plan[done] if done < len(plan) else "synthesize"


def build_graph(llm: LLMClient, wh: Warehouse, kb: KnowledgeBase, max_sql_retries: int = 2,
                max_plan_steps: int = 3) -> Any:
    g = StateGraph(AgentState)
    g.add_node("router", partial(route, llm=llm, max_steps=max_plan_steps))
    g.add_node("sql", partial(run_sql_agent, llm=llm, wh=wh, kb=kb, max_retries=max_sql_retries))
    g.add_node("forecast", partial(run_forecast_agent, llm=llm, wh=wh))
    g.add_node("knowledge", partial(run_knowledge_agent, llm=llm, kb=kb))
    g.add_node("synthesize", partial(synthesize, llm=llm))

    targets = ["sql", "forecast", "knowledge", "synthesize"]
    g.add_edge(START, "router")
    for node in ("router", "sql", "forecast", "knowledge"):
        g.add_conditional_edges(node, next_step, targets)
    g.add_edge("synthesize", END)
    return g.compile()
