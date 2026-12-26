"""Automatic Speech Recognition using faster-whisper for German audio.

Provides :func:`transcribe` that returns text, segments, timings and duration.
"""

from __future__ import annotations

from dataclasses import dataclass

from faster_whisper import WhisperModel


@dataclass
class TranscriptionResult:
    text: str
    segments: list[dict]
    duration_s: float
    asr_s: float
    rtf: float


def _load_model(size: str = "small", device: str = "cpu", compute_type: str = "int8") -> WhisperModel:
    """Load a Whisper model with reasonable defaults for a 16GB M2 Mac.

    ``compute_type`` of ``int8`` keeps memory low while staying fast on Apple Silicon.
    """
    return WhisperModel(
        size,
        device=device,
        compute_type=compute_type,
    )


def transcribe(
    audio_path: str,
    language: str = "de",
    beam_size: int = 5,
    vad_filter: bool = True,
) -> TranscriptionResult:
    """Transcribe ``audio_path`` using faster-whisper.

    Returns a ``TranscriptionResult`` with the full text, per-segment timings,
    and computed durations / RTF.

    Typical ``language`` values: ``"de"`` (German), ``"en"`` (English).

    Example::

        >>> result = transcribe("audio.wav", language="de")
        >>> print(result.text)
        >>> for seg in result.segments:
        ...     print(f"[{seg['start']:.1f}-{seg['end']:.1f}] {seg['text']}")
    """
    import time

    model = _load_model()
    t0 = time.time()
    segments, info = model.transcribe(
        audio_path,
        language=language,
        beam_size=beam_size,
        vad_filter=vad_filter,
    )  # no longer need metadata_errors kwarg on modern av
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
