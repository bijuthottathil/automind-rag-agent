"""AgentOps dashboard: latency, errors, tokens, cost, SLOs and per-run execution traces."""
import os

import httpx
import pandas as pd
import streamlit as st

API = os.getenv("AUTOMIND_API", "http://localhost:8000")
HEADERS = {"X-API-Key": k} if (k := os.getenv("AUTOMIND_API_KEY")) else {}
st.set_page_config(page_title="AutoMind AgentOps", page_icon="📈", layout="wide")
st.title("AgentOps")

window = st.sidebar.selectbox(
    "Window", [15, 60, 240, 1440], index=1,
    format_func=lambda m: f"last {m // 60} h" if m >= 60 else f"last {m} min")
summary = httpx.get(f"{API}/ops/summary", params={"window_minutes": window}, headers=HEADERS,
                    timeout=10).json()
slo = httpx.get(f"{API}/ops/slo", params={"window_minutes": window}, headers=HEADERS,
                timeout=10).json()
k = summary["kpis"]


def num(v, scale=1.0, nd=0):
    return round(float(v or 0) * scale, nd)


cols = st.columns(6)
cols[0].metric("Requests", k["requests"])
cols[1].metric("Error rate", f"{num(k['error_rate'], 100, 1)}%")
cols[2].metric("p50 latency", f"{num(k['p50_latency_ms'], 0.001, 2)} s")
cols[3].metric("p95 latency", f"{num(k['p95_latency_ms'], 0.001, 2)} s")
cols[4].metric("Avg retrieval", f"{num(k['avg_retrieval_ms'])} ms")
cols[5].metric("Cost / request", f"${num(k['avg_cost_usd'], 1, 4)}")

st.subheader(f"SLOs: {slo['status'].upper()}")
st.dataframe(pd.DataFrame(slo["checks"]).T, use_container_width=True)

c1, c2 = st.columns(2)
c1.subheader("By route")
c1.dataframe(pd.DataFrame(summary["by_route"]), use_container_width=True)
c2.subheader("Slowest steps (p95)")
c2.dataframe(pd.DataFrame(summary["slowest_steps"]), use_container_width=True)
st.subheader("Top errors")
st.dataframe(pd.DataFrame(summary["top_errors"]), use_container_width=True)

st.subheader("Recent runs")
status = st.selectbox("Status", ["all", "ok", "error", "abstained", "refused"])
runs = httpx.get(f"{API}/ops/runs", params={"limit": 100, **({} if status == "all" else
                                                               {"status": status})},
                 headers=HEADERS, timeout=10).json()
df = pd.DataFrame(runs)
st.dataframe(df, use_container_width=True)

if runs:
    run_id = st.selectbox("Inspect run", [r["run_id"] for r in runs])
    detail = httpx.get(f"{API}/ops/runs/{run_id}", headers=HEADERS, timeout=10).json()
    st.markdown(f"**Question:** {detail['question']}")
    st.markdown(f"**Answer:** {detail.get('answer') or '_none_'}")
    if detail.get("error"):
        st.error(detail["error"])
    spans = pd.DataFrame(detail["spans"])
    if not spans.empty:
        spans["start_ms"] = (pd.to_datetime(spans["started_at"]) - pd.to_datetime(
            spans["started_at"]).min()).dt.total_seconds() * 1000
        st.bar_chart(spans.set_index("name")["latency_ms"])
        st.dataframe(spans[["name", "kind", "status", "start_ms", "latency_ms", "input_tokens",
                            "output_tokens", "cost_usd", "error"]], use_container_width=True)
