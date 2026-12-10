"""Chainlit front end for the agent: shows each step (route, plan, research, verify) live."""
import json
import os
import uuid

import chainlit as cl
import httpx

API = os.getenv("REGRAG_API", "http://localhost:8000")
STEP_LABELS = {"router": "Routing", "planner": "Planning", "researcher": "Researching",
               "analyst": "Drafting", "verifier": "Verifying citations", "rag": "Searching"}


@cl.on_chat_start
async def start():
    cl.user_session.set("thread_id", str(uuid.uuid4()))   # short-term memory per chat


async def sse(client: httpx.AsyncClient, path: str, payload: dict):
    async with client.stream("POST", f"{API}{path}", json=payload) as r:
        event = None
        async for line in r.aiter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                yield event, line[5:].lstrip(" ")


@cl.on_message
async def on_message(message: cl.Message):
    payload = {"question": message.content, "thread_id": cl.user_session.get("thread_id"),
               "user_id": cl.user_session.get("id") or "demo"}
    answer = ""
    async with httpx.AsyncClient(timeout=180) as client:
        async for event, data in sse(client, "/agent", payload):
            if event == "step":
                step = json.loads(data)
                label = STEP_LABELS.get(step["node"])
                if label:
                    async with cl.Step(name=label) as s:
                        s.output = json.dumps({k: v for k, v in step.items() if k != "node"})
            elif event == "done":
                answer = json.loads(data)["answer"]
    await cl.Message(content=answer).send()

# TODO(week 7): wire thumbs up/down to POST {API}/feedback. Chainlit's feedback hook
# lives in its data layer and its API differs across versions, so check the docs for
# the version you pin before implementing.
