from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from retailpulse.config import PKG
from retailpulse.tools.forecast import forecast_daily, seasonal_naive, wape
from retailpulse.tools.retriever import KnowledgeBase
from retailpulse.tools.sql_guard import SQLRejected, guard_sql
from retailpulse.tools.warehouse import QueryResult, Warehouse

TABLES = {"stores", "products", "daily_sales", "fuel_sales", "store_traffic", "promotions"}


@pytest.mark.parametrize("sql", [
    "SELECT * FROM stores",
    "WITH t AS (SELECT store_id FROM stores) SELECT * FROM t",
    "SELECT store_id FROM stores UNION ALL SELECT store_id FROM fuel_sales",
])
def test_guard_allows_reads(sql: str) -> None:
    assert "LIMIT" in guard_sql(sql, TABLES).sql.upper()


@pytest.mark.parametrize("sql,reason", [
    ("DROP TABLE stores", "Only SELECT"),
    ("DELETE FROM stores", "Only SELECT"),
    ("SELECT 1; SELECT 2", "one SQL statement"),
    ("SELECT * FROM secrets", "Unknown table"),
    ("SELECT * FROM read_csv('/etc/passwd')", "not allowed"),
    ("SELECT * FROM other.stores", "Schema-qualified"),
    ("COPY stores TO 'out.csv'", "Only SELECT"),
    ("SELEC * FROM stores", "parse|SELECT"),
])
def test_guard_rejects(sql: str, reason: str) -> None:
    with pytest.raises(SQLRejected, match=reason):
        guard_sql(sql, TABLES)


def test_guard_keeps_existing_limit() -> None:
    assert guard_sql("SELECT * FROM stores LIMIT 5", TABLES).sql.endswith("LIMIT 5")


def test_engine_blocks_file_access_even_if_guard_missed(db_path: Path) -> None:
    wh = Warehouse(db_path)
    with pytest.raises(duckdb.PermissionException):
        wh.con.execute("SELECT * FROM read_csv('/etc/hostname')")
    with pytest.raises(duckdb.Error):
        wh.con.execute("CREATE TABLE x (a INT)")


def test_schema_text_comes_from_catalog(db_path: Path) -> None:
    text = Warehouse(db_path).schema_text()
    assert "fuel_and_store_transactions" in text and "Treat 2026-11-30 as 'today'" in text


def test_synthetic_data_invariants(db_path: Path) -> None:
    wh = Warehouse(db_path)
    conv = wh.df("SELECT SUM(fuel_and_store_transactions)/SUM(fuel_transactions) c FROM store_traffic "
                 "WHERE fuel_transactions > 0")["c"].iloc[0]
    assert 0.1 < conv < 0.4
    no_fuel = wh.df("SELECT COUNT(*) n FROM fuel_sales JOIN stores USING (store_id) WHERE NOT has_fuel")["n"].iloc[0]
    assert no_fuel == 0
    early = wh.df("SELECT COUNT(*) n FROM daily_sales d JOIN stores s USING (store_id) "
                  "WHERE d.sale_date < s.opened_date")["n"].iloc[0]
    assert early == 0


def test_retriever_finds_kpi_definition() -> None:
    kb = KnowledgeBase(PKG / "knowledge")
    hits = kb.search("how is fuel to store conversion calculated")
    assert hits[0].chunk.cite == "kpi_glossary#Fuel-to-store conversion"
    assert kb.search("capital of france") == []


def test_forecast_prefers_model_on_trending_seasonal_series() -> None:
    idx = pd.date_range("2025-01-01", periods=200, freq="D")
    rng = np.random.default_rng(0)
    y = pd.Series(100 + 0.8 * np.arange(200) + 15 * np.sin(2 * np.pi * np.arange(200) / 7)
                  + rng.normal(0, 2, 200), index=idx)
    res = forecast_daily(y, horizon=10)
    assert res.model == "holt_winters"
    assert res.wape_holt_winters < res.wape_seasonal_naive
    assert len(res.forecast) == 10 and all(r["lower"] <= r["value"] <= r["upper"] for r in res.forecast)


def test_forecast_needs_enough_history() -> None:
    with pytest.raises(ValueError):
        forecast_daily(pd.Series([1.0] * 20, index=pd.date_range("2025-01-01", periods=20)), 7)


def test_metrics() -> None:
    assert wape(np.array([10.0, 10.0]), np.array([8.0, 12.0])) == pytest.approx(0.2)
    assert list(seasonal_naive(pd.Series(range(14)), 9)) == [7, 8, 9, 10, 11, 12, 13, 7, 8]


def test_result_table_keeps_exact_figures() -> None:
    md = QueryResult(sql="", columns=["store_id", "revenue", "conversion", "units"],
                     rows=[("S16", 1619873.45, 0.23153, 1636)], row_count=1).to_markdown()
    assert "1619873.45" in md and "0.2315" in md and "1636" in md and "e+" not in md
