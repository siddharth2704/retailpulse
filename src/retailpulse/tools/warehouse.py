"""Read-only access to the DuckDB warehouse, with schema text for prompts."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from retailpulse.tools.sql_guard import GuardedSQL, guard_sql


def _fmt(v: Any) -> str:
    """Plain decimals the model can quote exactly: no scientific notation, no lost digits.

    Values >= 100 keep 2 decimals (money, litres); smaller ones keep 4 significant digits (ratios).
    """
    if v is None:
        return ""
    if isinstance(v, bool) or isinstance(v, int):
        return str(v)
    if isinstance(v, float) or type(v).__name__ == "Decimal":
        f = float(v)
        if math.isnan(f):
            return ""
        return f"{f:.2f}" if abs(f) >= 100 else f"{f:.4g}" if abs(f) >= 1e-4 or f == 0 else f"{f:.6f}"
    return str(v)


@dataclass
class QueryResult:
    sql: str
    columns: list[str]
    rows: list[tuple[Any, ...]]
    row_count: int
    truncated: bool = False

    def to_markdown(self, max_rows: int = 25) -> str:
        if not self.rows:
            return "(query returned no rows)"
        df = pd.DataFrame([[_fmt(v) for v in row] for row in self.rows[:max_rows]], columns=self.columns)
        text = df.to_markdown(index=False, disable_numparse=True)
        if self.row_count > max_rows:
            text += f"\n... {self.row_count - max_rows} more rows"
        return text


@dataclass
class Warehouse:
    path: Path
    _con: duckdb.DuckDBPyConnection | None = field(default=None, init=False, repr=False)

    @property
    def con(self) -> duckdb.DuckDBPyConnection:
        if self._con is None:
            if not Path(self.path).exists():
                raise FileNotFoundError(
                    f"No warehouse at {self.path}. Run `python -m retailpulse.data_gen` first.")
            con = duckdb.connect(str(self.path), read_only=True)
            con.execute("SET enable_external_access = false")
            con.execute("SET lock_configuration = true")
            self._con = con
        return self._con

    def tables(self) -> set[str]:
        rows = self.con.execute(
            "SELECT table_name FROM duckdb_tables() WHERE schema_name = 'main'").fetchall()
        return {r[0].lower() for r in rows}

    def schema_text(self) -> str:
        """Schema with column comments, generated from the catalog (never hand-maintained)."""
        tables = self.con.execute(
            "SELECT table_name, comment FROM duckdb_tables() WHERE schema_name='main' ORDER BY 1"
        ).fetchall()
        cols = self.con.execute(
            "SELECT table_name, column_name, data_type, comment FROM duckdb_columns() "
            "WHERE schema_name='main' ORDER BY table_name, column_index").fetchall()
        lines: list[str] = []
        for tname, tcomment in tables:
            lines.append(f"TABLE {tname} -- {tcomment or ''}")
            for t, c, dtype, comment in cols:
                if t == tname:
                    lines.append(f"  {c} {dtype} -- {comment or ''}")
        lo, hi = self.con.execute("SELECT min(sale_date), max(sale_date) FROM daily_sales").fetchone()
        lines.append(f"\nData covers {lo} to {hi}. Treat {hi} as 'today' for relative dates.")
        return "\n".join(lines)

    def data_end(self) -> str:
        return str(self.con.execute("SELECT max(sale_date) FROM daily_sales").fetchone()[0])

    def run(self, sql: str, max_rows: int = 200) -> QueryResult:
        guarded: GuardedSQL = guard_sql(sql, self.tables(), max_rows=max_rows)
        cur = self.con.execute(guarded.sql)
        columns = [d[0] for d in cur.description]
        rows = cur.fetchall()
        return QueryResult(sql=guarded.sql, columns=columns, rows=rows, row_count=len(rows),
                           truncated=len(rows) >= max_rows)

    def df(self, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
        """Trusted, parameterised queries written in code (not by the LLM)."""
        return self.con.execute(sql, params or []).df()

    def distinct(self, table: str, column: str) -> list[str]:
        assert table in self.tables()
        return [r[0] for r in self.con.execute(
            f'SELECT DISTINCT "{column}" FROM {table} ORDER BY 1').fetchall()]
