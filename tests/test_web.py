import json

from fastapi.testclient import TestClient

from web.server import app

client = TestClient(app)


def test_page_and_preset():
    assert "amanncodes" in client.get("/").text
    lines = client.post("/api/fit", json={"preset": "cat"}).text.splitlines()
    body = json.loads(lines[-1])["result"]
    assert len(body["snapshots"]) == 50 and body["budget"] == 114


def test_bad_requests():
    assert client.post("/api/fit", json={"preset": "../x"}).text.count("error") == 1
    assert client.post("/api/fit", json={}).text.count("error") == 1
