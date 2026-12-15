"""Offline evaluation of the full agent graph against a labelled question set.

Metrics
  routing_accuracy     plan matches the expected agent(s) (order matters for multi-step)
  sql_execution_acc    the agent's query result contains the gold query's result
                       (column names and extra columns ignored, numbers within 0.5%)
  knowledge_cite_acc   the answer cites at least one expected section
  forecast_request_acc the extracted forecast request matches the labelled fields
  grounded_rate        answers with no numbers missing from the evidence

Usage:  python eval/run_eval.py [--limit N] [--sleep 2]
Results go to eval/results/<timestamp>.json and to MLflow (experiment: retailpulse-eval).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from retailpulse.config import Settings
from retailpulse.copilot import RetailPulse
from retailpulse.tracking import track

HERE = Path(__file__).parent


def _close(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, bool) or isinstance(b, bool):
            return a == b
        if math.isclose(a, b, rel_tol=0.005, abs_tol=0.0005):
            return True
        return math.isclose(a * 100, b, rel_tol=0.005) or math.isclose(a, b * 100, rel_tol=0.005)
    return str(a).strip().lower() == str(b).strip().lower()


def result_matches(gold: list[tuple[Any, ...]], got: list[list[Any]]) -> bool:
    """Every gold row must match a distinct agent row on all gold values; row counts equal."""
    if len(gold) != len(got):
        return False
    remaining = [list(r) for r in got]
    for g in gold:
        hit = next((i for i, r in enumerate(remaining)
                    if all(any(_close(gv, rv) for rv in r) for gv in g)), None)
        if hit is None:
            return False
        remaining.pop(hit)
    return True


def score(item: dict[str, Any], ans: Any, rp: RetailPulse) -> dict[str, Any]:
    kind = item["type"]
    out: dict[str, Any] = {"id": item["id"], "type": kind, "plan": ans.plan,
                           "grounded": not ans.unverified_numbers, "latency_s": ans.latency_s,
                           "llm_calls": ans.llm_calls, "tokens": ans.input_tokens + ans.output_tokens}
    # An explicit gold_plan wins: e.g. a SQL question naming a KPI is routed knowledge -> sql by design.
    expected_plan = item.get("gold_plan") or {"sql": ["sql"], "knowledge": ["knowledge"], "forecast": ["forecast"]}.get(kind)
    out["route_ok"] = ans.plan == expected_plan
    if "gold_sql" in item:
        gold = rp.wh.run(item["gold_sql"]).rows
        sql_steps = [s for s in ans.steps if s["agent"] == "sql" and s.get("ok")]
        got = sql_steps[-1]["detail"]["rows"] if sql_steps else []
        out["sql_ok"] = bool(sql_steps) and result_matches(gold, got)
        out["sql"] = sql_steps[-1]["detail"]["sql"] if sql_steps else None
        out["sql_attempts"] = ans.sql_attempts
    if kind == "knowledge":
        cites = [c for s in ans.steps if s["agent"] == "knowledge" for c in s["detail"].get("citations", [])]
        out["cite_ok"] = any(c in item["gold_cites"] for c in cites)
    if kind == "forecast":
        steps = [s for s in ans.steps if s["agent"] == "forecast" and s.get("ok")]
        req = steps[0]["detail"]["request"] if steps else {}
        out["forecast_ok"] = bool(steps) and all(req.get(k) == v for k, v in item["gold_request"].items())
        out["request"] = req
    out["answer"] = ans.answer
    out["unverified_numbers"] = ans.unverified_numbers
    return out


def rate(rows: list[dict[str, Any]], key: str) -> float:
    vals = [r[key] for r in rows if key in r]
    return round(sum(vals) / len(vals), 4) if vals else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=2.0, help="pause between questions (free-tier rate limits)")
    ap.add_argument("--only", default="", help="comma-separated ids")
    args = ap.parse_args()

    items = [json.loads(line) for line in (HERE / "questions.jsonl").read_text().splitlines() if line.strip()]
    if args.only:
        keep = set(args.only.split(","))
        items = [i for i in items if i["id"] in keep]
    if args.limit:
        items = items[: args.limit]

    base = Settings()
    settings = Settings(**{**base.__dict__, "experiment": "retailpulse-eval"})
    rp = RetailPulse(settings)
    rows: list[dict[str, Any]] = []
    with track(settings, f"eval-{settings.llm_model}") as run:
        for n, item in enumerate(items, 1):
            try:
                ans = rp.ask(item["question"], run_name=item["id"], nested=True)
                row = score(item, ans, rp)
            except Exception as e:  # noqa: BLE001
                row = {"id": item["id"], "type": item["type"], "error": repr(e), "route_ok": False}
                for k in ("sql_ok", "cite_ok", "forecast_ok"):
                    if (k == "sql_ok" and "gold_sql" in item) or (k == "cite_ok" and item["type"] == "knowledge") \
                            or (k == "forecast_ok" and item["type"] == "forecast"):
                        row[k] = False
            rows.append(row)
            flags = " ".join(f"{k}={'Y' if row[k] else 'N'}" for k in ("route_ok", "sql_ok", "cite_ok", "forecast_ok") if k in row)
            print(f"[{n}/{len(items)}] {item['id']}: {flags}")
            time.sleep(args.sleep)

        summary = {
            "model": settings.llm_model, "n": len(rows),
            "routing_accuracy": rate(rows, "route_ok"),
            "sql_execution_acc": rate(rows, "sql_ok"),
            "knowledge_cite_acc": rate(rows, "cite_ok"),
            "forecast_request_acc": rate(rows, "forecast_ok"),
            "grounded_rate": rate(rows, "grounded"),
            "mean_latency_s": rate(rows, "latency_s"),
            "mean_llm_calls": rate(rows, "llm_calls"),
            "mean_sql_attempts": rate(rows, "sql_attempts"),
        }
        run.params({"model": settings.llm_model, "n_questions": len(rows)})
        run.metrics({k: v for k, v in summary.items() if isinstance(v, float) and not math.isnan(v)})
        run.json(rows, "eval_rows.json")

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, default=str))
    print(json.dumps(summary, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
