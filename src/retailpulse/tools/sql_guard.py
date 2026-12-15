"""Static checks on LLM-written SQL before it touches the warehouse.

This is one of three layers. The others: the DuckDB connection is opened
read-only, and external file/network access is switched off on it
(see warehouse.py). The guard exists so bad SQL is rejected with a clear
message the SQL agent can learn from, instead of a raw engine error.
"""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp

DENIED_FUNCTIONS = {
    "read_csv", "read_csv_auto", "read_parquet", "parquet_scan", "read_json", "read_json_auto",
    "read_ndjson", "read_text", "read_blob", "glob", "getenv", "query", "query_table",
    "sniff_csv", "httpfs",
}
DENIED_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Copy,
    exp.Command, exp.Pragma, exp.Attach, exp.Detach, exp.Merge, exp.Set, exp.Use,
)


class SQLRejected(ValueError):
    """Raised when SQL fails a guard check. The message is shown to the LLM."""


@dataclass(frozen=True)
class GuardedSQL:
    sql: str
    tables: frozenset[str]


def guard_sql(sql: str, allowed_tables: set[str], max_rows: int = 200) -> GuardedSQL:
    sql = sql.strip().rstrip(";").strip()
    if not sql:
        raise SQLRejected("Empty query.")
    try:
        statements = sqlglot.parse(sql, read="duckdb")
    except sqlglot.errors.ParseError as e:
        raise SQLRejected(f"SQL does not parse: {str(e).splitlines()[0]}") from e
    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise SQLRejected("Exactly one SQL statement is allowed.")
    tree = statements[0]

    if not isinstance(tree, exp.Query):
        raise SQLRejected(f"Only SELECT queries are allowed, got {type(tree).__name__}.")
    for node in tree.walk():
        if isinstance(node, DENIED_NODES):
            raise SQLRejected(f"{type(node).__name__} is not allowed; queries are read-only.")
        if isinstance(node, exp.Func):
            name = (node.sql_name() if not isinstance(node, exp.Anonymous) else node.name).lower()
            if name in DENIED_FUNCTIONS:
                raise SQLRejected(f"Function {name}() is not allowed.")

    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    used: set[str] = set()
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise SQLRejected("Table functions are not allowed; query the warehouse tables only.")
        name = table.name.lower()
        if table.db or table.catalog:
            raise SQLRejected("Schema-qualified table names are not allowed.")
        if name in cte_names:
            continue
        if name not in allowed_tables:
            raise SQLRejected(
                f"Unknown table '{name}'. Available tables: {', '.join(sorted(allowed_tables))}.")
        used.add(name)

    # Cap result size without changing the query's own LIMIT if it is smaller.
    limit = tree.args.get("limit")
    if limit is None:
        tree = tree.limit(max_rows)
    out = tree.sql(dialect="duckdb")
    return GuardedSQL(sql=out, tables=frozenset(used))
