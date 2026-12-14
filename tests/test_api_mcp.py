import asyncio
import json

from fastapi.testclient import TestClient

from automind.api.main import app
from automind.mcp_server import server


def test_health_and_metrics():
    c = TestClient(app)
    assert c.get("/healthz").json() == {"status": "ok"}
    body = c.get("/metrics").text
    assert "automind_requests_total" in body and "automind_step_latency_seconds" in body


def test_mcp_lists_tools_and_runs_calculator():
    async def run():
        names = {t.name for t in await server.list_tools()}
        assert {"search_documents", "search_inventory", "out_the_door_price"} <= names
        res = await server.call_tool("aged_price", {"list_price": 20000, "days_in_stock": 50})
        return json.loads(res.content[0].text)

    assert asyncio.run(run())["price"] == 19400


def test_auth_required_and_ops_roles(monkeypatch):
    from automind import auth, config
    from automind.access import Principal

    monkeypatch.setenv("AUTH_REQUIRED", "true")
    config.get_settings.cache_clear()
    keys = {"am_staff": Principal("s1", "staff"), "am_cust": Principal("c1", "customer")}
    monkeypatch.setattr(auth, "authenticate", lambda k: keys.get(k))
    import automind.api.main as api
    monkeypatch.setattr(api.trace_store, "list_runs", lambda limit, status: [])
    c = TestClient(app)
    assert c.post("/query", json={"question": "hello there"}).status_code == 401
    assert c.get("/ops/runs", headers={"X-API-Key": "am_wrong"}).status_code == 401
    assert c.get("/ops/runs", headers={"X-API-Key": "am_cust"}).status_code == 403
    assert c.get("/ops/runs", headers={"Authorization": "Bearer am_staff"}).json() == []
    assert c.get("/healthz").status_code == 200                # probes stay open
    config.get_settings.cache_clear()


def test_mcp_tools_act_as_the_caller(monkeypatch):
    """HTTP: the bearer key's role reaches retrieval. stdio: MCP_API_KEY, else least access."""
    from automind import access, auth
    from automind import mcp_server as m
    from automind.access import Principal

    keys = {"am_staff": Principal("s1", "staff")}
    monkeypatch.setattr(auth, "authenticate", lambda k: keys.get(k))
    tok = asyncio.run(m.ApiKeyVerifier().verify_token("am_staff"))
    assert tok.client_id == "s1" and tok.claims["role"] == "staff"
    assert asyncio.run(m.ApiKeyVerifier().verify_token("am_nope")) is None

    seen = []
    monkeypatch.setattr(m.docs, "list_sources", lambda: seen.append(access.current()) or [])
    monkeypatch.delenv("MCP_API_KEY", raising=False)
    monkeypatch.delenv("MCP_ROLE", raising=False)
    m.sources()                                         # stdio, nothing configured
    monkeypatch.setenv("MCP_API_KEY", "am_staff")
    m.sources()                                         # stdio with a key
    monkeypatch.setattr(m, "get_access_token", lambda: tok)
    m.sources()                                         # HTTP bearer token
    assert [p.role for p in seen] == ["customer", "staff", "staff"]
    assert access.current().user_id == "anon"           # the role does not leak past the call

    monkeypatch.setattr(m, "get_access_token", lambda: None)
    monkeypatch.setenv("MCP_API_KEY", "am_revoked")
    import pytest
    with pytest.raises(PermissionError):
        m.sources()
