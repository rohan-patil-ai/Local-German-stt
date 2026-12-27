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


def test_email_without_at_redacted():
    # ASR writes an address without the "@": "rohanpatilatgmail.com"
    out, entities = redact("Mein E-Mail-ID ist rohanpatilatgmail.com")
    assert "[EMAIL]" in out
    assert "rohanpatilatgmail.com" not in out
    assert entities[0].label == "EMAIL"


def test_spoken_at_email_redacted():
    out, _ = redact("Schreib an max at gmail.com bitte.")
    assert "[EMAIL]" in out
    assert "gmail.com" not in out


def test_street_address_redacted():
    out, entities = redact("Und mein Adressor ist Kriegel-Steiner-Strasse, München.")
    assert "[ADDRESS]" in out
    assert "München" not in out
    assert entities[0].label == "ADDRESS"


def test_street_word_without_number_is_not_redacted():
    text = "Der Umweg über den Arbeitsplatz war lang."
    out, entities = redact(text)
    assert out == text
    assert entities == []


def test_asr_hyphenated_phone_redacted():
    # Whisper drops the leading 0 and puts a dash between every digit
    out, entities = redact("Meine Handynummer ist 1-5-5-1-0-8-3-0-3-4 und das ist sie.")
    assert "[PHONE]" in out
    assert "1-5-5" not in out
    assert entities[0].label == "PHONE"


def test_bare_and_spaced_phone_redacted():
    out, _ = redact("Ruf an unter 15 51 08 30 34.")
    assert "[PHONE]" in out
    out, _ = redact("Ruf an unter 1551083034.")
    assert "[PHONE]" in out


def test_street_with_number_and_city_without_comma():
    out, entities = redact("Ich wohne jetzt im Kriegelscheinerstraße 14 München.")
    assert "[ADDRESS]" in out
    assert "Kriegelscheinerstraße" not in out
    assert entities[0].value == "Kriegelscheinerstraße 14 München"


def test_space_separated_strasse_redacted():
    # ASR splits the compound: "Kriegelsteiner Straße 14, München"
    out, entities = redact("Ich wohne im Kriegelsteiner Straße 14, München.")
    assert entities[0].label == "ADDRESS"
    assert entities[0].value == "Kriegelsteiner Straße 14, München"
    assert "Kriegelsteiner" not in out and "München" not in out


def test_street_number_in_city_redacted():
    out, entities = redact("Ich wohne in der Kriegelsteiner Straße 14 in München.")
    assert entities[0].label == "ADDRESS"
    assert entities[0].value == "Kriegelsteiner Straße 14 in München"


def test_date_is_not_a_phone():
    text = "Am 12.05.2024 war es warm."
    out, entities = redact(text)
    assert "[PHONE]" not in out
    assert entities == []


def test_asr_sample_redacts_phone_and_address():
    text = (
        "Hallo, mein Name ist Rohan und ich bin 23 Jahre alt. "
        "Meine Handynummer ist 1-5-5-1-0-8-3-0-3-4 und ich wohne jetzt im "
        "Kriegelscheinerstraße 14 München."
    )
    out, entities = redact(text)
    assert [e.label for e in entities] == ["PHONE", "ADDRESS"]
    assert "Kriegelscheinerstraße" not in out
    assert "1-5-5" not in out


def test_redact_text_shape():
    result = redact_text("Mail me at a@b.de")
    assert set(result) == {"redacted_text", "entities"}
    assert result["entities"][0]["label"] == "EMAIL"
    assert result["entities"][0]["value"] == "a@b.de"


def test_iban_not_confused_with_phone():
    out, _ = redact("IBAN: DE89 3704 0044 0532 0130 00")
    assert "[IBAN]" in out
    assert "[PHONE]" not in out