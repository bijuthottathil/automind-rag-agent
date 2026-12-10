from fastapi.testclient import TestClient

from regrag.api.main import app


def test_health_and_metrics():
    c = TestClient(app)
    assert c.get("/healthz").json() == {"status": "ok"}
    body = c.get("/metrics").text
    assert "regrag_requests_total" in body
