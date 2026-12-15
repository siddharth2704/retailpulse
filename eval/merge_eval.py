"""Merge an interrupted eval run with its --only completion into one summary.

Free-tier rate limits can stop `run_eval.py` partway. Finish the missing ids with
`python eval/run_eval.py --only q05,q06,...`, then merge:

Usage:  python eval/merge_eval.py eval/results/<partial>.json eval/results/<completion>.json [--out merged.json]

Rows that errored in the partial run are replaced by the completion's rows for the same id.
The summary is recomputed with run_eval.rate, exactly as a single uninterrupted run would compute it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("run_eval", HERE / "run_eval.py")
run_eval = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(run_eval)  # type: ignore[union-attr]


def merge(partial: dict, completion: dict) -> dict:
    if partial["summary"]["model"] != completion["summary"]["model"]:
        raise ValueError("The two runs used different models; they cannot be merged.")
    done = {r["id"]: r for r in partial["rows"] if "error" not in r}
    for r in completion["rows"]:
        done.setdefault(r["id"], r)
    order = [json.loads(x)["id"] for x in (HERE / "questions.jsonl").read_text().splitlines() if x.strip()]
    rows = [done[i] for i in order if i in done]
    rate = run_eval.rate
    summary = {
        "model": partial["summary"]["model"], "n": len(rows),
        "routing_accuracy": rate(rows, "route_ok"),
        "sql_execution_acc": rate(rows, "sql_ok"),
        "knowledge_cite_acc": rate(rows, "cite_ok"),
        "forecast_request_acc": rate(rows, "forecast_ok"),
        "grounded_rate": rate(rows, "grounded"),
        "mean_latency_s": rate(rows, "latency_s"),
        "mean_llm_calls": rate(rows, "llm_calls"),
        "mean_sql_attempts": rate(rows, "sql_attempts"),
    }
    missing = [i for i in order if i not in done]
    errored = [r["id"] for r in rows if "error" in r]
    return {"summary": summary, "rows": rows, "missing": missing, "errored": errored}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("partial", type=Path)
    ap.add_argument("completion", type=Path)
    ap.add_argument("--out", type=Path, help="write merged summary and rows here")
    args = ap.parse_args()

    merged = merge(json.loads(args.partial.read_text()), json.loads(args.completion.read_text()))
    print(json.dumps(merged["summary"], indent=2))
    print(f"missing: {merged['missing'] or 'none'} | still errored: {merged['errored'] or 'none'}")
    if args.out:
        args.out.write_text(json.dumps({"summary": merged["summary"], "rows": merged["rows"]}, indent=2, default=str))
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
