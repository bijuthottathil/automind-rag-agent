"""AutoMind chat (Streamlit): streams agent steps, shows citations, trace stats and feedback.

Sidebar "Prompt versions (testing)", staff and admin only: answer with older prompt versions to
show what they got wrong, optionally side by side with the current versions. Those answers are
labelled as tests, skip the answer cache and use their own conversation memory."""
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
# Prompts a tester can swap, in the order a question meets them
TESTABLE = {"router": "Router (which path answers)", "sql_filter": "SQL filter (inventory search)",
            "inventory_answer": "Inventory answer", "answer": "Document answer",
            "analyst": "Agent answer (comparisons)"}


@st.cache_data(ttl=60, show_spinner=False)
def prompt_catalog() -> dict | None:
    """Pinned and available versions, or None when this key may not choose versions."""
    try:
        r = httpx.get(f"{API}/prompts", headers=HEADERS, timeout=10)
        return r.json() if r.status_code == 200 else None
    except httpx.HTTPError:
        return None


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


def show_answer(item: dict, key: str) -> None:
    if item.get("prompt_versions"):
        used = ", ".join(f"{k} {v}" for k, v in sorted(item["prompt_versions"].items()))
        st.warning(f"Test answer with older prompts: {used}", icon="🧪")
    st.markdown(item["answer"])
    t = item.get("trace", {})
    st.caption(f"intent {item.get('intent')} · route {item.get('route')} · "
               f"{t.get('latency_ms', 0) / 1000:.1f}s · {t.get('input_tokens', 0)}+"
               f"{t.get('output_tokens', 0)} tokens · ${t.get('cost_usd', 0):.4f} · "
               f"run {item['run_id'][:8]}")
    c1, c2, _ = st.columns([1, 1, 8])
    c1.button("👍", key=f"up{key}", on_click=send_feedback, args=(item, 1))
    c2.button("👎", key=f"down{key}", on_click=send_feedback, args=(item, -1))


for i, item in enumerate(ss.history):
    st.chat_message("user").write(item["q"])
    with st.chat_message("assistant"):
        if "current" in item:                       # side-by-side comparison
            left, right = st.columns(2)
            with left:
                st.markdown("**Older prompts (test)**")
                show_answer(item["test"], f"{i}t")
            with right:
                st.markdown("**Current prompts**")
                show_answer(item["current"], f"{i}c")
        else:
            show_answer(item, str(i))

with st.sidebar:
    st.subheader("Try")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            ss.pending = ex
    if st.button("New conversation"):
        ss.thread_id, ss.history = str(uuid.uuid4()), []
        st.rerun()

    overrides: dict[str, str] = {}
    compare = False
    catalog = prompt_catalog()
    if catalog:
        with st.expander("Prompt versions (testing)", expanded=False):
            st.caption("Answer with an older prompt to show what it got wrong. Only these test "
                       "answers change; nobody else's, and never the eval scores.")
            for name, label in TESTABLE.items():
                versions = catalog["available"].get(name, [])
                pinned = catalog["pinned"].get(name)
                if not versions or not pinned:
                    continue
                pick = st.selectbox(f"{label} (current {pinned})", versions,
                                    index=versions.index(pinned), key=f"pv_{name}")
                if pick != pinned:
                    overrides[name] = pick
            compare = st.toggle("Compare with current prompts", value=True,
                                disabled=not overrides)
            if overrides and st.button("Reset to current"):
                for name in TESTABLE:
                    ss.pop(f"pv_{name}", None)
                st.rerun()
        if overrides:
            st.warning("Testing: " + ", ".join(f"{k} {v}" for k, v in overrides.items()),
                       icon="🧪")

question = st.chat_input("Ask about a vehicle, policy, inventory or reviews") or ss.pop(
    "pending", None)
def ask(question: str, versions: dict[str, str], label: str) -> dict:
    """One question to /agent. Test versions get their own conversation memory, so an old
    prompt's mistakes never leak into the normal conversation."""
    payload = {"question": question, "user_id": "streamlit",
               "thread_id": ss.thread_id + ("-test" if versions else "")}
    if versions:
        payload["prompt_versions"] = versions
    result: dict = {}
    with st.status(f"{label}…", expanded=False) as status:
        for event, data in sse(payload):
            if event == "step":
                step = json.loads(data)
                if step["node"] in STEP_LABELS:
                    status.write(f"{STEP_LABELS[step['node']]} "
                                 f"{json.dumps({k: v for k, v in step.items() if k != 'node'})}")
            elif event == "done":
                result = json.loads(data)
            elif event == "error":
                st.error(json.loads(data)["error"])
        status.update(label=f"{label}: done", state="complete")
    return result


if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        if overrides and compare:
            test = ask(question, overrides, "Older prompts")
            current = ask(question, {}, "Current prompts")
            entry = {"q": question, "test": {"q": question, **test},
                     "current": {"q": question, **current}} if test and current else None
        else:
            result = ask(question, overrides, "Older prompts" if overrides else "Working")
            entry = {"q": question, **result} if result else None
    if entry:
        ss.history.append(entry)
        st.rerun()
