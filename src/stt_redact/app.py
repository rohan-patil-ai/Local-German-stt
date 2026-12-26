"""FastAPI app for ``de-stt-redact``.

Endpoints
---------
- ``POST /transcribe`` – multipart/form-data audio → ``{text, redacted_text, entities, duration_s, asr_s, rtf}``
- ``POST /redact`` – JSON ``{text}`` → ``{redacted_text, entities}``
- ``GET /healthz`` – health status
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse

from .asr import transcribe
from .redact import redact_text

app = FastAPI(title="de-stt-redact", version="0.1.0")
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
