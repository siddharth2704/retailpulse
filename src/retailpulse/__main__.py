"""CLI: python -m retailpulse "Which 5 stores had the highest gross margin last month?" """

from __future__ import annotations

import argparse
import json

from retailpulse.copilot import RetailPulse


def main() -> None:
    ap = argparse.ArgumentParser(prog="retailpulse")
    ap.add_argument("question")
    ap.add_argument("--trace", action="store_true", help="print plan, SQL and evidence")
    args = ap.parse_args()

    ans = RetailPulse().ask(args.question)
    print(ans.answer)
    if ans.unverified_numbers:
        print(f"\n[warning] numbers not found in evidence: {', '.join(ans.unverified_numbers)}")
    print(f"\n[{' -> '.join(ans.plan)} | {ans.latency_s}s | {ans.llm_calls} LLM calls | "
          f"{ans.input_tokens + ans.output_tokens} tokens]")
    if args.trace:
        for s in ans.steps:
            print(f"\n--- {s['agent']} ({'ok' if s.get('ok') else 'FAILED'})\n{s['evidence']}")
            if s["agent"] == "sql" and s["detail"].get("errors"):
                print("self-corrections:", json.dumps(s["detail"]["errors"], indent=2))


if __name__ == "__main__":
    main()
