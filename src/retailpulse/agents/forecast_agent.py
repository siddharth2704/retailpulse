"""Forecast agent: the LLM only fills a typed request; code builds the query and the model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from retailpulse.agents import AgentState, StepOutput
from retailpulse.llm import LLMClient, parse_json
from retailpulse.tools.forecast import forecast_daily
from retailpulse.tools.warehouse import Warehouse

SYSTEM = """ROLE: forecast_planner
Turn the question into a forecast request. Use only values from the allowed lists; use null when the question does not restrict that field.

Reply with JSON only:
{"metric": "units" | "revenue" | "fuel_litres",
 "store_id": <store id or null>, "city": <city or null>, "region": <region or null>,
 "category": <category or null>, "horizon_days": <integer 1-60>}

Notes: fuel questions use metric fuel_litres and category null. "Next week" = 7 days, "next month" = 30 days. Default horizon 14."""


@dataclass
class ForecastRequest:
    metric: str = "units"
    store_id: str | None = None
    city: str | None = None
    region: str | None = None
    category: str | None = None
    horizon_days: int = 14

    def describe(self) -> str:
        scope = self.store_id or self.city or self.region or "all stores"
        what = "fuel litres" if self.metric == "fuel_litres" else f"{self.category or 'all-category'} {self.metric}"
        return f"{what} for {scope}, next {self.horizon_days} days"


def _pick(value: Any, allowed: list[str]) -> str | None:
    if value is None:
        return None
    v = str(value).strip().lower()
    for a in allowed:
        if a.lower() == v:
            return a
    return None


def validate_request(raw: dict[str, Any], wh: Warehouse) -> ForecastRequest:
    metric = str(raw.get("metric", "units")).lower()
    if metric not in {"units", "revenue", "fuel_litres"}:
        metric = "units"
    try:
        horizon = int(raw.get("horizon_days", 14))
    except (TypeError, ValueError):
        horizon = 14
    return ForecastRequest(
        metric=metric,
        store_id=_pick(raw.get("store_id"), wh.distinct("stores", "store_id")),
        city=_pick(raw.get("city"), wh.distinct("stores", "city")),
        region=_pick(raw.get("region"), wh.distinct("stores", "region")),
        category=None if metric == "fuel_litres" else _pick(raw.get("category"), wh.distinct("products", "category")),
        horizon_days=max(1, min(60, horizon)),
    )


def load_series(req: ForecastRequest, wh: Warehouse) -> pd.Series:
    where, params = ["1=1"], []
    for col, val in (("s.store_id", req.store_id), ("s.city", req.city), ("s.region", req.region)):
        if val:
            where.append(f"{col} = ?")
            params.append(val)
    if req.metric == "fuel_litres":
        sql = (f"SELECT f.sale_date AS d, SUM(f.litres) AS v FROM fuel_sales f JOIN stores s USING (store_id) "
               f"WHERE {' AND '.join(where)} GROUP BY 1 ORDER BY 1")
    else:
        if req.category:
            where.append("p.category = ?")
            params.append(req.category)
        col = "units" if req.metric == "units" else "revenue"
        sql = (f"SELECT d.sale_date AS d, SUM(d.{col}) AS v FROM daily_sales d "
               f"JOIN stores s USING (store_id) JOIN products p USING (sku) "
               f"WHERE {' AND '.join(where)} GROUP BY 1 ORDER BY 1")
    df = wh.df(sql, params)
    if df.empty:
        raise ValueError(f"No history for {req.describe()}.")
    series = df.set_index(pd.to_datetime(df["d"]))["v"].astype(float)
    # A store opening mid-history is a structural break in an aggregate series:
    # train only on the period after the newest included store opened.
    store_where = [w for w in where if not w.startswith("p.")]
    store_params = params[: len(store_where) - 1]
    newest = wh.df(f"SELECT MAX(s.opened_date) AS o FROM stores s WHERE {' AND '.join(store_where)}",
                   store_params)["o"].iloc[0]
    if newest is not None and not pd.isna(newest):
        series = series[series.index >= pd.Timestamp(newest)]
    return series


def run_forecast_agent(state: AgentState, llm: LLMClient, wh: Warehouse) -> dict[str, Any]:
    question = state["question"]
    allowed = (f"store_id: {wh.distinct('stores', 'store_id')}\ncity: {wh.distinct('stores', 'city')}\n"
               f"region: {wh.distinct('stores', 'region')}\ncategory: {wh.distinct('products', 'category')}")
    try:
        raw = parse_json(llm.ask(SYSTEM, f"ALLOWED VALUES\n{allowed}\n\nQUESTION\n{question}"))
        req = validate_request(raw, wh)
        result = forecast_daily(load_series(req, wh), req.horizon_days)
    except Exception as e:  # noqa: BLE001
        step: StepOutput = {"agent": "forecast", "ok": False,
                            "evidence": f"Forecast failed: {e}", "detail": {"error": str(e)}}
        return {"steps": [step]}
    weekly = pd.DataFrame(result.forecast)
    head = weekly.head(7).to_markdown(index=False)
    evidence = (f"Request: {req.describe()} (history ends {wh.data_end()}).\n{result.summary()}\n"
                f"First days of the forecast (value with approx. 95% band):\n{head}")
    step = {"agent": "forecast", "ok": True, "evidence": evidence,
            "detail": {"request": req.__dict__, **result.to_dict()}}
    return {"steps": [step]}
