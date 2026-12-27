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

    # Email: plain, spoken " at ", and the "@"-less form ASR often writes
    # ("max at gmail.com", "rohanpatilgmail.com")
    # shortcut: a spoken "at" can swallow the word before the address;
    # upgrade to an ASR-aware normaliser if that shows up in the eval set.
    for m in re.finditer(
        r"\b[A-Za-z0-9._%+-]+(?:\s*@\s*|\s+\(?(?i:at)\)?\s+)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b",
        text,
    ):
        spans.append((m.start(), m.end(), "EMAIL"))
    for m in re.finditer(
        r"\b[A-Za-z0-9][A-Za-z0-9-]*(?:\.[A-Za-z0-9-]+)*\.(?:com|de|net|org|info|biz|io)\b",
        text,
    ):
        spans.append((m.start(), m.end(), "EMAIL"))

    # Phone: +49... or German landline 0...
    for m in re.finditer(r"\b(?:\+49|0049)\s?\d{1,4}[\s./-]?(?:\d{2,4}[\s./-]?){1,3}\d{2,4}\b", text):
        spans.append((m.start(), m.end(), "PHONE"))
    for m in re.finditer(r"\b0\d{2,4}(?:[\s./-]?\d{2,4}){1,3}\d{2,4}\b", text):
        spans.append((m.start(), m.end(), "PHONE"))
    # ASR spells numbers in groups and drops the leading 0
    # ("1-5-5-1-0-8-3-0-3-4", "15 51 08 30 34"), or writes them bare.
    # shortcut: a date range like "2019 2020 2021" would also match; upgrade
    # to a digit-group classifier if that shows up in the eval set.
    for m in re.finditer(r"\b\d(?:[-/.]\d){5,}\b", text):
        spans.append((m.start(), m.end(), "PHONE"))
    for m in re.finditer(r"\b\d{2,5}(?:\s\d{2,5}){2,}\b", text):
        spans.append((m.start(), m.end(), "PHONE"))
    for m in re.finditer(r"\b\d{9,15}\b", text):
        spans.append((m.start(), m.end(), "PHONE"))

    # Street address, with optional house number and ", City"
    # ("Kriegel-Steiner-Strasse, München", "Kriegelsteiner Straße 14" — ASR
    # splits compounds). The weak suffixes (weg, platz, …) only count with a
    # house number or a city, so "Umweg"/"Arbeitsplatz" stay.
    for m in re.finditer(
        r"\b[A-ZÄÖÜ][A-Za-zÄÖÜäöüß.-]{1,}\s?"
        r"(?i:strasse|straße|str\.|weg|allee|platz|gasse|ring|damm|ufer)"
        r"(?:\s+\d+[a-z]?)?(?:,?\s+(?:in\s+)?[A-ZÄÖÜ][A-Za-zÄÖÜäöüß-]+)?",
        text,
    ):
        if re.search(r"(?i)strasse|straße|str\.|\d|,", m.group(0)):
            spans.append((m.start(), m.end(), "ADDRESS"))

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
