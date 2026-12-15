from __future__ import annotations

import json

from conftest import ScriptedModel

from retailpulse.agents.router import heuristic_plan
from retailpulse.agents.synthesizer import unverified_numbers
from retailpulse.config import Settings
from retailpulse.copilot import RetailPulse


def router(plan: list[str]) -> str:
    return json.dumps({"plan": plan, "reason": "test"})


def test_sql_agent_self_corrects_after_bad_query(settings: Settings) -> None:
    model = ScriptedModel({
        "router": router(["sql"]),
        "sql_analyst": [
            "```sql\nSELECT store, SUM(revenue) FROM daily_sales GROUP BY 1\n```",  # wrong column
            "```sql\nSELECT store_id, ROUND(SUM(revenue), 2) AS revenue FROM daily_sales "
            "GROUP BY 1 ORDER BY 2 DESC LIMIT 1\n```",
        ],
        "synthesizer": lambda s, u: "The top store is in the evidence.",
    })
    ans = RetailPulse(settings, model).ask("Which store had the highest revenue?")
    sql_step = ans.steps[0]
    assert ans.plan == ["sql"] and sql_step["ok"]
    assert sql_step["detail"]["attempts"] == 2
    assert "store" in sql_step["detail"]["errors"][0]["error"].lower()
    # The retry prompt must carry the failed SQL and its error back to the model.
    retry_prompt = [u for role, u in model.seen if role == "sql_analyst"][1]
    assert "IT FAILED WITH" in retry_prompt
    assert ans.llm_calls == 4 and ans.input_tokens == 40


def test_destructive_sql_is_rejected_and_reported(settings: Settings) -> None:
    model = ScriptedModel({
        "router": router(["sql"]),
        "sql_analyst": "```sql\nDROP TABLE stores\n```",
        "synthesizer": "I could not answer this question.",
    })
    ans = RetailPulse(settings, model).ask("Delete the stores table")
    assert not ans.steps[0]["ok"]
    assert ans.steps[0]["detail"]["attempts"] == settings.max_sql_retries + 1
    assert all("Only SELECT" in e["error"] for e in ans.steps[0]["detail"]["errors"])


def test_multi_step_plan_passes_definition_into_sql(settings: Settings) -> None:
    model = ScriptedModel({
        "router": router(["knowledge", "sql"]),
        "knowledge": "Conversion = fuel_and_store_transactions / fuel_transactions "
                     "[kpi_glossary#Fuel-to-store conversion].",
        "sql_analyst": "```sql\nSELECT ROUND(SUM(fuel_and_store_transactions)/SUM(fuel_transactions), 4) "
                       "AS conversion FROM store_traffic WHERE fuel_transactions > 0\n```",
        "synthesizer": lambda s, u: "Network conversion is in the table.",
    })
    ans = RetailPulse(settings, model).ask("What is our fuel-to-store conversion and how is it defined?")
    assert [s["agent"] for s in ans.steps] == ["knowledge", "sql"]
    sql_prompt = [u for role, u in model.seen if role == "sql_analyst"][0]
    assert "[knowledge step]" in sql_prompt and "fuel_and_store_transactions" in sql_prompt
    assert ans.steps[0]["detail"]["citations"] == ["kpi_glossary#Fuel-to-store conversion"]


def test_forecast_agent_validates_llm_request(settings: Settings) -> None:
    model = ScriptedModel({
        "router": router(["forecast"]),
        # store id that does not exist and an out-of-range horizon must be cleaned, not trusted
        "forecast_planner": json.dumps({"metric": "units", "store_id": "S99", "city": None, "region": None,
                                        "category": "beverages", "horizon_days": 400}),
        "synthesizer": lambda s, u: "Forecast is in the evidence.",
    })
    ans = RetailPulse(settings, model).ask("Forecast beverage units for next year")
    step = ans.steps[0]
    assert step["ok"], step["evidence"]
    req = step["detail"]["request"]
    assert req["store_id"] is None and req["category"] == "Beverages" and req["horizon_days"] == 60
    assert len(step["detail"]["forecast"]) == 60


def test_knowledge_refuses_without_llm_call(settings: Settings) -> None:
    model = ScriptedModel({"router": router(["knowledge"])})
    ans = RetailPulse(settings, model).ask("What is the capital of France?")
    assert ans.answer == "The knowledge base does not cover this."
    assert ans.llm_calls == 1  # router only


def test_router_falls_back_on_bad_json(settings: Settings) -> None:
    model = ScriptedModel({
        "router": "I think SQL is best",
        "sql_analyst": "```sql\nSELECT COUNT(*) AS n FROM stores\n```",
        "synthesizer": "There are stores.",
    })
    ans = RetailPulse(settings, model).ask("How many stores do we have?")
    assert ans.plan == ["sql"] and "fallback" in ans.route_reason


def test_heuristic_plan() -> None:
    assert heuristic_plan("Forecast diesel litres for next week") == ["forecast"]
    assert heuristic_plan("What is the promo approval rule?") == ["knowledge"]
    assert heuristic_plan("Top 5 SKUs by revenue in Pune") == ["sql"]


def test_grounding_check_flags_invented_numbers() -> None:
    evidence = "| conversion |\n| 0.2315 |\nrevenue 1234567.89"
    assert unverified_numbers("Conversion was 23.2% on revenue of 12,34,568 INR.", evidence) == []
    assert unverified_numbers("Conversion was 23.2% and margin 41.7%.", evidence) == ["41.7"]
    assert unverified_numbers("Top 5 stores in 2026.", evidence) == []


def test_grounding_accepts_exact_and_lakh_forms_of_table_values() -> None:
    evidence = "| S16 | 1619873.45 |"
    assert unverified_numbers("S16 made 1,619,873.45 INR, about 16.2 lakh or 1.62 million.", evidence) == []


def test_knowledge_citations_in_cjk_brackets_are_recorded(settings: Settings) -> None:
    model = ScriptedModel({
        "router": router(["knowledge"]),
        "knowledge": "Central merchandising approves network-wide promotions【promo_playbook#Approval】.",
    })
    ans = RetailPulse(settings, model).ask("Who has to approve a network-wide promotion?")
    step = ans.steps[0]
    assert step["ok"] and "promo_playbook#Approval" in step["detail"]["citations"]
    assert "[promo_playbook#Approval]" in ans.answer and "【" not in ans.answer
