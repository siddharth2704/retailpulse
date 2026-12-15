from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from retailpulse.tools.warehouse import Warehouse

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_eval", ROOT / "eval" / "run_eval.py")
run_eval = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
spec.loader.exec_module(run_eval)  # type: ignore[union-attr]


def test_result_matching_ignores_aliases_and_extra_columns() -> None:
    gold = [("S01", 0.2315), ("S02", 0.19)]
    assert run_eval.result_matches(gold, [["S02", 19.0, "x"], ["S01", 23.15, "y"]])
    assert not run_eval.result_matches(gold, [["S01", 0.2315]])
    assert not run_eval.result_matches(gold, [["S01", 0.30], ["S02", 0.19]])


def test_every_gold_query_runs(db_path: Path) -> None:
    wh = Warehouse(db_path)
    items = [json.loads(x) for x in (ROOT / "eval" / "questions.jsonl").read_text().splitlines() if x.strip()]
    assert len(items) >= 20
    for item in items:
        if "gold_sql" in item:
            wh.run(item["gold_sql"])


def test_routing_uses_gold_plan_when_present() -> None:
    from types import SimpleNamespace

    ans = SimpleNamespace(plan=["knowledge", "sql"], unverified_numbers=[], latency_s=0.0, llm_calls=0,
                          input_tokens=0, output_tokens=0, steps=[], answer="", sql_attempts=0)
    labelled = {"id": "x", "type": "sql", "gold_plan": ["knowledge", "sql"]}
    assert run_eval.score(labelled, ans, None)["route_ok"]
    assert not run_eval.score({"id": "y", "type": "sql"}, ans, None)["route_ok"]
