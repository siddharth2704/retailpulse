"""Streamlit demo:  streamlit run app.py"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from retailpulse.copilot import RetailPulse

st.set_page_config(page_title="RetailPulse", layout="wide")
st.title("RetailPulse")
st.caption("Multi-agent analytics copilot for fuel + convenience retail (synthetic data)")

EXAMPLES = [
    "Which 5 stores had the highest shop revenue in October 2026?",
    "What was our network fuel-to-store conversion in October 2026, and is it above the network target?",
    "Forecast Beverages units for store S01 for the next 14 days.",
    "Can we run a Car Care promotion in a store without a fuel forecourt?",
]


@st.cache_resource
def copilot() -> RetailPulse:
    return RetailPulse()


choice = st.selectbox("Try an example", [""] + EXAMPLES)
question = st.text_input("Ask a question", value=choice)
if question:
    with st.spinner("Planning and running agents..."):
        ans = copilot().ask(question, run_name="streamlit")
    st.markdown(ans.answer)
    if ans.unverified_numbers:
        st.warning(f"Numbers not found in the evidence: {', '.join(ans.unverified_numbers)}")
    st.caption(f"Plan: {' -> '.join(ans.plan)} · {ans.latency_s}s · {ans.llm_calls} LLM calls · "
               f"{ans.input_tokens + ans.output_tokens} tokens")
    for step in ans.steps:
        with st.expander(f"{step['agent']} step ({'ok' if step.get('ok') else 'failed'})"):
            d = step["detail"]
            if step["agent"] == "sql" and d.get("sql"):
                st.code(d["sql"], language="sql")
                if d.get("rows"):
                    st.dataframe(pd.DataFrame(d["rows"], columns=d["columns"]))
                if d.get("errors"):
                    st.write("Self-corrections:", d["errors"])
            elif step["agent"] == "forecast" and d.get("forecast"):
                df = pd.DataFrame(d["forecast"]).set_index("date")
                st.line_chart(df[["value", "lower", "upper"]])
                st.write(step["evidence"])
            else:
                st.write(step["evidence"])
