from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_ok() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_request_id_echoed_or_generated() -> None:
    assert client.get("/health", headers={"X-Request-ID": "abc123"}).headers["X-Request-ID"] == (
        "abc123"
    )
    assert len(client.get("/health").headers["X-Request-ID"]) == 32
