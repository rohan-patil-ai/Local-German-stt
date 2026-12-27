from fastapi.testclient import TestClient

from local_german_stt import app as app_module


def test_healthz_requires_token(monkeypatch):
    monkeypatch.setattr(app_module, "STT_TOKEN", "secret123")
    app_module._hits.clear()
    client = TestClient(app_module.app)
    assert client.get("/healthz").status_code == 401
    assert client.get(
        "/healthz", headers={"Authorization": "Bearer secret123"}
    ).status_code == 200


def test_healthz_rate_limit(monkeypatch):
    monkeypatch.setattr(app_module, "STT_TOKEN", "secret123")
    app_module._hits.clear()
    app_module.RATE_LIMIT = 2
    client = TestClient(app_module.app)
    headers = {"Authorization": "Bearer secret123"}
    assert client.get("/healthz", headers=headers).status_code == 200
    assert client.get("/healthz", headers=headers).status_code == 200
    assert client.get("/healthz", headers=headers).status_code == 429