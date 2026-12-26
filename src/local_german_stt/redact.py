"""PII redaction for German text (regex-based, simple v1)."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Entity:
    label: str
    start: int
    end: int
    value: str


def _find_matches(text: str) -> list[tuple[int, int, str]]:
    """Return (start, end, label) for each PII match, longest/leftmost first."""
    spans: list[tuple[int, int, str]] = []

    # IBAN: DE + 2 check digits + 18 remaining alphanumerics (22 chars total, spaces allowed)
    for m in re.finditer(r"\bDE\d{2}(?:[\s]?[A-Z0-9]){18,22}\b", text):
        value = re.sub(r"\s", "", m.group(0))
        if re.fullmatch(r"DE\d{2}[A-Z0-9]{18}", value):
            spans.append((m.start(), m.end(), "IBAN"))

    # Email
    for m in re.finditer(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", text):
        spans.append((m.start(), m.end(), "EMAIL"))

    # Phone: +49... or German landline 0...
    for m in re.finditer(r"\b(?:\+49|0049)\s?\d{1,4}[\s./-]?(?:\d{2,4}[\s./-]?){1,3}\d{2,4}\b", text):
        spans.append((m.start(), m.end(), "PHONE"))
    for m in re.finditer(r"\b0\d{2,4}(?:[\s./-]?\d{2,4}){1,3}\d{2,4}\b", text):
        spans.append((m.start(), m.end(), "PHONE"))

    # Postal code + city, e.g. "10115 Berlin"
    for m in re.finditer(r"\b\d{5}\b\s+[A-Za-zÄÖÜäöüß]{2,40}", text):
        spans.append((m.start(), m.end(), "PLZ"))

    return spans


def redact(text: str) -> tuple[str, list[Entity]]:
    """Redact PII from ``text``. Returns (redacted_text, entities)."""
    spans = _find_matches(text)
    # Resolve overlaps: keep longest, then leftmost
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    chosen: list[tuple[int, int, str]] = []
    last_end = 0
    for start, end, label in spans:
        if start < last_end:
            continue
        chosen.append((start, end, label))
        last_end = end
    chosen.sort(key=lambda s: s[0])

    entities = [Entity(label, s, e, text[s:e]) for s, e, label in chosen]

    chars = list(text)
    for start, end, label in reversed(chosen):
        chars[start:end] = list(f"[{label}]")

    return "".join(chars), entities


def redact_text(text: str) -> dict:
    redacted_text, entities = redact(text)
    return {
        "redacted_text": redacted_text,
        "entities": [
            {"label": e.label, "start": e.start, "end": e.end, "value": e.value}
            for e in entities
        ],
    }


__all__ = ["Entity", "redact", "redact_text"]
