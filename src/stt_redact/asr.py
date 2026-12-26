"""Automatic Speech Recognition using faster-whisper for German audio.

Provides :func:`transcribe` that returns text, segments, timings and duration.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from faster_whisper import WhisperModel


@dataclass
class TranscriptionResult:
    text: str
    segments: list[dict]
    duration_s: float
    asr_s: float
    rtf: float


@lru_cache(maxsize=2)
def _load_model(size: str = "small", device: str = "cpu", compute_type: str = "int8") -> WhisperModel:
    """Load a Whisper model with reasonable defaults for a 16GB M2 Mac.

    ``compute_type`` of ``int8`` keeps memory low while staying fast on Apple Silicon.
    The model is cached so repeated calls (live streaming) don't reload it.
    """
    return WhisperModel(
        size,
        device=device,
        compute_type=compute_type,
    )


def transcribe(
    audio: str | np.ndarray,
    language: str = "de",
    beam_size: int = 5,
    vad_filter: bool = True,
    condition_on_previous_text: bool = True,
) -> TranscriptionResult:
    """Transcribe an audio file path or a 16 kHz mono float32 numpy array.

    Returns a ``TranscriptionResult`` with the full text, per-segment timings,
    and computed durations / RTF.

    Typical ``language`` values: ``"de"`` (German), ``"en"`` (English).

    Example::

        >>> result = transcribe("audio.wav", language="de")
        >>> print(result.text)
        >>> for seg in result.segments:
        ...     print(f"[{seg['start']:.1f}-{seg['end']:.1f}] {seg['text']}")
    """
    model = _load_model()
    t0 = time.time()
    segments, info = model.transcribe(
        audio,
        language=language,
        beam_size=beam_size,
        vad_filter=vad_filter,
        condition_on_previous_text=condition_on_previous_text,
    )
    asr_s = time.time() - t0

    segs: list[dict] = []
    text_parts: list[str] = []
    for seg in segments:
        segs.append(
            {
                "id": seg.id,
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
                "language": info.language,
            }
        )
        text_parts.append(seg.text)

    full_text = " ".join(text_parts)
    duration_s = info.duration

    # Rough RTF (real-time factor) = asr_s / duration_s if duration_s > 0 else 0.0
    rtf = asr_s / duration_s if duration_s > 0 else 0.0

    return TranscriptionResult(
        text=full_text,
        segments=segs,
        duration_s=duration_s,
        asr_s=asr_s,
        rtf=rtf,
    )
