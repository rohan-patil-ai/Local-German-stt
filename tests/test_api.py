from fastapi.testclient import TestClient

from local_german_stt import app as app_module
from local_german_stt.app import app
from local_german_stt.asr import TranscriptionResult

client = TestClient(app)


def test_healthz():
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_index_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "Local-German-stt" in r.text
    for el in ('id="mic"', 'id="file"', 'id="opts"'):  # recorder, upload, redaction tiles
        assert el in r.text


def test_redact_endpoint():
    r = client.post("/redact", json={"text": "Mail an max@example.com"})
    assert r.status_code == 200
    body = r.json()
    assert "[EMAIL]" in body["redacted_text"]
    assert body["entities"][0]["label"] == "EMAIL"


def test_transcribe_endpoint(monkeypatch):
    def fake_transcribe(path, **kwargs):
        return TranscriptionResult(
            text="Meine Mail ist max@example.com",
            segments=[{"id": 0, "start": 0.0, "end": 1.0, "text": "x", "language": "de"}],
            duration_s=2.0,
            asr_s=0.5,
            rtf=0.25,
        )

    monkeypatch.setattr(app_module, "transcribe", fake_transcribe)
    r = client.post(
        "/transcribe",
        files={"file": ("a.wav", b"RIFF....WAVE", "audio/wav")},
    )
    assert r.status_code == 200
    body = r.json()
    assert "[EMAIL]" in body["redacted_text"]
    assert body["language"] == "de"
    assert body["rtf"] == 0.25


def test_ws_transcribe_streams(monkeypatch):
    def fake_transcribe(audio, **kwargs):
        return TranscriptionResult(
            text="Meine Mail ist max@example.com",
            segments=[],
            duration_s=1.0,
            asr_s=0.1,
            rtf=0.1,
        )

    monkeypatch.setattr(app_module, "transcribe", fake_transcribe)
    with client.websocket_connect("/ws/transcribe") as ws:
        ws.send_bytes(b"\x00\x00\x00\x00")
        body = ws.receive_json()
    assert body["text"] == "Meine Mail ist max@example.com"
    assert "[EMAIL]" in body["redacted_text"]
    assert body["entities"][0]["label"] == "EMAIL"
    assert body["duration_s"] == 1.0
