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
