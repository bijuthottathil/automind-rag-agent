"""AutoMind chat (Streamlit): streams agent steps, shows citations, trace stats and feedback."""
import json
import os
import uuid

import httpx
import streamlit as st

API = os.getenv("AUTOMIND_API", "http://localhost:8000")
# Required when the API runs with AUTH_REQUIRED=true: python -m automind.auth create ...
HEADERS = {"X-API-Key": k} if (k := os.getenv("AUTOMIND_API_KEY")) else {}
STEP_LABELS = {"router": "Classifying intent", "rag": "Searching documents",
               "sql": "Querying inventory", "planner": "Planning", "researcher": "Researching",
               "analyst": "Drafting", "verifier": "Verifying citations"}
EXAMPLES = ["What are the maintenance requirements for a Toyota RAV4?",
            "Does the dealership warranty cover transmission repairs?",
            "Which SUVs under $30,000 have AWD?",
            "Compare the Honda CR-V and Toyota RAV4.",
            "What are the most common complaints about the vehicles we sell?"]

st.set_page_config(page_title="AutoMind AI", page_icon="🚗", layout="wide")
st.title("AutoMind AI")
st.caption("AutoCorp Motors assistant: vehicles, inventory, warranty, pricing and reviews. "
           "Demo data is synthetic.")
ss = st.session_state
ss.setdefault("thread_id", str(uuid.uuid4()))
ss.setdefault("history", [])


def sse(payload: dict):
    with httpx.Client(timeout=180, headers=HEADERS) as client, \
            client.stream("POST", f"{API}/agent", json=payload) as r:
        event = None
        for line in r.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                yield event, line[5:].lstrip(" ")


def send_feedback(item: dict, rating: int) -> None:
    httpx.post(f"{API}/feedback", json={"run_id": item["run_id"], "question": item["q"],
                                        "answer": item["answer"], "rating": rating},
               headers=HEADERS, timeout=10)
    st.toast("Thanks for the feedback")


for i, item in enumerate(ss.history):
    st.chat_message("user").write(item["q"])
    with st.chat_message("assistant"):
        st.markdown(item["answer"])
        t = item.get("trace", {})
        st.caption(f"intent {item.get('intent')} · route {item.get('route')} · "
                   f"{t.get('latency_ms', 0) / 1000:.1f}s · {t.get('input_tokens', 0)}+"
                   f"{t.get('output_tokens', 0)} tokens · ${t.get('cost_usd', 0):.4f} · "
                   f"run {item['run_id'][:8]}")
        c1, c2, _ = st.columns([1, 1, 10])
        c1.button("👍", key=f"up{i}", on_click=send_feedback, args=(item, 1))
        c2.button("👎", key=f"down{i}", on_click=send_feedback, args=(item, -1))

with st.sidebar:
    st.subheader("Try")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            ss.pending = ex
    if st.button("New conversation"):
        ss.thread_id, ss.history = str(uuid.uuid4()), []
        st.rerun()

question = st.chat_input("Ask about a vehicle, policy, inventory or reviews") or ss.pop(
    "pending", None)
if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"), st.status("Working…", expanded=False) as status:
        result = {}
        for event, data in sse({"question": question, "thread_id": ss.thread_id,
                                "user_id": "streamlit"}):
            if event == "step":
                step = json.loads(data)
                if step["node"] in STEP_LABELS:
                    status.write(f"{STEP_LABELS[step['node']]} "
                                 f"{json.dumps({k: v for k, v in step.items() if k != 'node'})}")
            elif event == "done":
                result = json.loads(data)
            elif event == "error":
                st.error(json.loads(data)["error"])
        status.update(label="Done", state="complete")
    if result:
        ss.history.append({"q": question, **result})
        st.rerun()
