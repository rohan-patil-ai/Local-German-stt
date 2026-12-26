"""FastAPI app for ``Local-German-stt``.

Endpoints
---------
- ``POST /transcribe`` – multipart/form-data audio → ``{text, redacted_text, entities, duration_s, asr_s, rtf}``
- ``POST /redact`` – JSON ``{text}`` → ``{redacted_text, entities}``
- ``GET /healthz`` – health status
- ``WS /ws/transcribe`` – stream 16 kHz mono float32 PCM in, get live transcript + redaction back
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from .asr import transcribe
from .redact import redact_text

app = FastAPI(title="Local-German-stt", version="0.1.0")
STATIC = Path(__file__).resolve().parent / "static"

@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok"}


@app.post("/transcribe")
async def transcribe_endpoint(file: UploadFile = File(...)) -> dict:  # noqa: B008
    import os
    import tempfile

    # Write uploaded file to temp so faster-whisper can read it
    suffix = os.path.splitext(file.filename or ".wav")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        result = transcribe(tmp_path)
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
async def redact_endpoint(payload: dict) -> dict:
    """Redact PII from a raw JSON payload.

    Expected: {"text": "…"}
    Returns: {"redacted_text": "...", "entities": [...]}
    """
    text = payload.get("text", "")
    return redact_text(text)


@app.websocket("/ws/transcribe")
async def ws_transcribe(ws: WebSocket) -> None:
    """Live transcription: client streams 16 kHz mono float32 PCM chunks.

    Each chunk re-transcribes the accumulated buffer and returns the running
    transcript plus redaction, so the UI can update as the user speaks.
    """
    await ws.accept()
    buf = np.zeros(0, dtype=np.float32)
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            raw = msg.get("bytes")
            if not raw:
                continue
            # shortcut: re-transcribes the whole buffer on every chunk (~1s);
            # fine for voice notes, switch to VAD-segmented streaming past ~2 min
            buf = np.concatenate([buf, np.frombuffer(raw, dtype=np.float32)])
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
