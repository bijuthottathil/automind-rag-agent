"""Testing old prompt versions from the UI: one request answers with them, nobody else does."""
import json
from operator import add
from typing import Annotated, TypedDict

import pytest
from fastapi.testclient import TestClient

from automind import prompt_registry as pr


def test_override_applies_only_inside_the_block():
    pinned = pr.system("router", "v3")
    with pr.using_versions({"router": "v1"}) as used:
        assert used == {"router": "v1"}
        assert pr.system("router", "v3") == pr.get_prompt("router", "v1")["system"].strip()
        assert pr.system("sql_filter", "v3") == pr.get_prompt("sql_filter", "v3")["system"].strip()
    assert pr.system("router", "v3") == pinned and pr.active() == {}


def test_only_real_versions_and_never_the_judge():
    have = pr.available()
    assert have["router"][:3] == ["v1", "v2", "v3"] and "judge" not in have
    with pytest.raises(ValueError):
        pr.validate({"router": "v99"})
    with pytest.raises(ValueError):
        pr.validate({"judge": "v1"})


def test_override_reaches_parallel_graph_branches():
    """The agent fans out to researchers with Send; each branch must see the test version."""
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Send

    class S(TypedDict):
        seen: Annotated[list, add]

    g = StateGraph(S)
    g.add_node("branch", lambda _: {"seen": [pr.resolve("analyst", "v2")]})
    g.add_conditional_edges(START, lambda _: [Send("branch", {}) for _ in range(3)])
    g.add_edge("branch", END)
    app = g.compile()
    with pr.using_versions({"analyst": "v1"}):
        assert app.invoke({"seen": []})["seen"] == ["v1"] * 3
    with pr.using_versions({"router": "v2"}):
        assert app.invoke({"seen": []})["seen"] == ["v2"] * 3   # unset prompts stay pinned
    assert app.invoke({"seen": []})["seen"] == ["v2"] * 3


class FakeGraph:
    """Stands in for the LangGraph agent: records the router version each request used."""
    def __init__(self):
        self.used = []

    def get_state(self, _config):
        return type("St", (), {"values": {}})()

    def stream(self, _inputs, _config, stream_mode):
        self.used.append(pr.resolve("router", "v3"))
        yield {"router": {"intent": "warranty_policy", "route": "rag"}}
        yield {"rag": {"answer": "ok [1]", "citations": [], "route": "rag"}}


@pytest.fixture
def api(monkeypatch):
    import automind.api.main as m
    from automind import auth, config
    from automind.access import Principal

    monkeypatch.setenv("AUTH_REQUIRED", "true")
    config.get_settings.cache_clear()
    keys = {"am_staff": Principal("s1", "staff"), "am_cust": Principal("c1", "customer")}
    monkeypatch.setattr(auth, "authenticate", lambda k: keys.get(k))
    fake = FakeGraph()
    monkeypatch.setattr(m, "graph", lambda: fake)
    cache = {"lookups": 0, "stores": 0}
    def count(kind):
        return lambda *a: cache.__setitem__(kind, cache[kind] + 1)

    monkeypatch.setattr(m.answer_cache, "lookup", count("lookups"))
    monkeypatch.setattr(m.answer_cache, "store", count("stores"))
    monkeypatch.setattr(m, "guard", lambda stage, text: m.Screened(text=text))
    yield TestClient(m.app), fake, cache
    config.get_settings.cache_clear()


def staff(c, body):
    return c.post("/query", json=body, headers={"X-API-Key": "am_staff"})


def test_staff_can_test_old_versions_and_skip_the_cache(api):
    c, fake, cache = api
    r = staff(c, {"question": "is the doc fee negotiable?", "prompt_versions": {"router": "v1"}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert fake.used == ["v1"] and body["prompt_versions"] == {"router": "v1"}
    assert body["app_version"].endswith("+test")
    assert cache == {"lookups": 0, "stores": 0}           # test answers never touch the cache

    r = staff(c, {"question": "is the doc fee negotiable?"})  # a normal request after it
    assert fake.used == ["v1", "v3"] and r.json()["prompt_versions"] is None
    assert not r.json()["app_version"].endswith("+test") and cache["lookups"] == 1


def test_customers_and_unknown_versions_are_refused(api):
    c, fake, _ = api
    body = {"question": "is the doc fee negotiable?", "prompt_versions": {"router": "v1"}}
    assert c.post("/query", json=body, headers={"X-API-Key": "am_cust"}).status_code == 403
    assert c.get("/prompts", headers={"X-API-Key": "am_cust"}).status_code == 403
    bad = {**body, "prompt_versions": {"router": "v99"}}
    assert staff(c, bad).status_code == 422
    assert fake.used == []                                  # nothing ran


def test_prompt_catalog_lists_pinned_and_available(api):
    c, _, _ = api
    cat = c.get("/prompts", headers={"X-API-Key": "am_staff"}).json()
    assert cat["pinned"]["router"] == "v3" and cat["pinned"]["answer"] == "v2"
    assert "v1" in cat["available"]["router"] and "judge" not in cat["available"]
    assert json.dumps(cat)
