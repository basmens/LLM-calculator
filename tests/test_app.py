from fastapi.testclient import TestClient
from services.addition.app import app


client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_add_endpoint():
    r = client.post("/add", json={"operands": [10, 20, 30]})
    assert r.status_code == 200
    assert r.json() == {"result": 60}


def test_add_validation_error():
    r = client.post("/add", json={"operands": []})
    assert r.status_code == 400


def test_add_accepts_floats():
    r = client.post("/add", json={"operands": [1.5, 2.5]})
    assert r.status_code == 200
    assert abs(r.json()["result"] - 4.0) < 1e-9
