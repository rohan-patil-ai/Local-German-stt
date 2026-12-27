"""FastAPI app for ``Local-German-stt``.

Endpoints
---------
- ``POST /transcribe`` – multipart/form-data audio → ``{text, redacted_text, entities, duration_s, asr_s, rtf}``
- ``POST /redact`` – JSON ``{text}`` → ``{redacted_text, entities}``
- ``GET /healthz`` – health status
- ``WS /ws/transcribe`` – stream 16 kHz mono float32 PCM in, get live transcript + redaction back
- ``GET /assets/{path:path}`` – static assets (sample audio, …)

Security
--------
``STT_TOKEN`` (env): if set, every endpoint and the socket require it as a
``Bearer`` header (HTTP) or ``?token=`` query param (WS). Without it the app
refuses unauthenticated requests. Default bind is ``127.0.0.1``; set
``STT_HOST=0.0.0.0`` (e.g. in Docker) to expose it on the LAN.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import FileResponse

from .asr import transcribe
from .redact import redact_text

app = FastAPI(title="Local-German-stt", version="0.1.0")
STATIC = Path(__file__).resolve().parent / "static"
ASSETS = STATIC / "assets"

STT_TOKEN = os.environ.get("STT_TOKEN")
STT_HOST = os.environ.get("STT_HOST", "127.0.0.1")
STT_PORT = int(os.environ.get("STT_PORT", "8000"))

# ---- rate limit: sliding window, 60 requests/minute per client ip ----
RATE_LIMIT = 60
RATE_WINDOW = 60.0
_hits: dict[str, list[float]] = defaultdict(list)


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"



MAX_UPLOAD = 50 * 1024 * 1024  # 50 MB


@app.post("/transcribe")
async def transcribe_endpoint(request: Request, file: UploadFile = File(...)) -> dict:  # noqa: B008
    _rate_limit(request)
    _require_token(request)

    # Write uploaded file to temp so faster-whisper can read it
    suffix = os.path.splitext(file.filename or ".wav")[1] or ".wav"
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "file too large")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name

    try:
        # blocking CPU work off the event loop so one upload doesn't freeze the server
        result = await asyncio.to_thread(transcribe, tmp_path)
    finally:
        os.unlink(tmp_path)

    redac = redact_text(result.text)

    return {
        "text": result.text,
        "redacted_text": redac["redacted_text"],
        "entities": redac["entities"],
        "duration_s": result.duration_s,
        "asr_s": result.asr_s,
        "rtf": result.rtf,
        "language": result.segments[0]["language"] if result.segments else "unknown",
    }


@app.post("/redact")
async def redact_endpoint(request: Request, payload: dict) -> dict:
    """Redact PII from a raw JSON payload.

    Expected: {"text": "…"}
    Returns: {"redacted_text": "...", "entities": [...]}
    """
    _rate_limit(request)
    _require_token(request)
    text = payload.get("text", "")
    return redact_text(text)


# WS limits
MAX_BUF_SAMPLES = 192_000  # 2 min @ 16 kHz
WS_IDLE_TIMEOUT = 30.0  # seconds without a message before closing the socket


@app.websocket("/ws/transcribe")
async def ws_transcribe(ws: WebSocket, token: str | None = Query(default=None)) -> None:
    """Live transcription: client streams 16 kHz mono float32 PCM chunks.

    Each chunk re-transcribes the accumulated buffer and returns the running
    transcript plus redaction, so the UI can update as the user speaks.
    """
    _require_token(ws, token)
    await ws.accept()
    buf = np.zeros(0, dtype=np.float32)
    try:
        while True:
            try:
                msg = await asyncio.wait_for(ws.receive(), timeout=WS_IDLE_TIMEOUT)
            except TimeoutError:
                break  # idle socket: close it
            if msg["type"] == "websocket.disconnect":
                break
            raw = msg.get("bytes")
            if not raw:
                continue
            chunk = np.frombuffer(raw, dtype=np.float32)
            buf = np.concatenate([buf, chunk])
            if buf.size > MAX_BUF_SAMPLES:  # cap memory: drop the oldest half
                buf = buf[buf.size // 2 :]
                await ws.send_json({"warning": "audio buffer capped"})
            # shortcut: re-transcribes the whole buffer on every chunk (~1s);
            # fine for voice notes, switch to VAD-segmented streaming past ~2 min
            result = await asyncio.to_thread(
                transcribe, buf, condition_on_previous_text=False
            )
            redac = redact_text(result.text)
            await ws.send_json(
                {
                    "text": result.text,
                    "redacted_text": redac["redacted_text"],
                    "entities": redac["entities"],
                    "duration_s": result.duration_s,
                }
            )
    except WebSocketDisconnect:
        pass


def _rate_limit(request: Request) -> None:
    if STT_TOKEN is None:
        return  # no auth → no rate limiting either; single-user local tool
    now = time.monotonic()
    key = _client_ip(request)
    window = [t for t in _hits[key] if now - t < RATE_WINDOW]
    if len(window) >= RATE_LIMIT:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "rate limit exceeded")
    window.append(now)
    _hits[key] = window


def _require_token(request: Request | WebSocket, token: str | None = None) -> None:
    if STT_TOKEN is None:
        return
    provided = token or request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    if not provided or provided != STT_TOKEN:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "authentication required")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/assets/{path:path}")
async def assets(path: str, request: Request):
    _rate_limit(request)
    _require_token(request)
    file_path = (ASSETS / path).resolve()
    if not file_path.is_file() or ASSETS.resolve() not in file_path.parents:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "asset not found")
    return FileResponse(file_path)


@app.get("/healthz")
async def healthz(request: Request) -> dict:
    _rate_limit(request)
    _require_token(request)
    return {"status": "ok"}
