from fastapi.testclient import TestClient

from web.server import app

client = TestClient(app)


def test_page_and_preset():
    assert "amanncodes" in client.get("/").text
    body = client.post("/api/fit", json={"preset": "cat"}).json()
    assert len(body["snapshots"]) == 50 and body["budget"] == 114


def test_bad_requests():
    assert client.post("/api/fit", json={"preset": "../x"}).status_code == 404
    assert client.post("/api/fit", json={}).status_code == 422
