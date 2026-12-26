from local_german_stt.redact import redact, redact_text


def test_email_redacted():
    out, entities = redact("Schreib an max.mustermann@example.com bitte.")
    assert "[EMAIL]" in out
    assert "max.mustermann@example.com" not in out
    assert entities[0].label == "EMAIL"


def test_phone_redacted():
    out, _ = redact("Meine Nummer ist 0171-23456789.")
    assert "[PHONE]" in out
    assert "0171-23456789" not in out


def test_iban_redacted():
    out, _ = redact("Die IBAN lautet DE89 3704 0044 0532 0130 00.")
    assert "[IBAN]" in out
    assert "DE89" not in out


def test_plz_redacted():
    out, _ = redact("Ich wohne in 10115 Berlin.")
    assert "[PLZ]" in out
    assert "10115" not in out


def test_no_pii_unchanged():
    text = "Der Himmel ist heute blau."
    out, entities = redact(text)
    assert out == text
    assert entities == []


def test_redact_text_shape():
    result = redact_text("Mail me at a@b.de")
    assert set(result) == {"redacted_text", "entities"}
    assert result["entities"][0]["label"] == "EMAIL"
    assert result["entities"][0]["value"] == "a@b.de"


def test_iban_not_confused_with_phone():
    out, _ = redact("IBAN: DE89 3704 0044 0532 0130 00")
    assert "[IBAN]" in out
    assert "[PHONE]" not in out
