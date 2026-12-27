from local_german_stt.train import select_samples


def row(sentence, accent="Deutschland Deutsch", up=2, down=0):
    return {"sentence": sentence, "accent": accent, "up_votes": up, "down_votes": down}


def test_keeps_validated_redaction_rows_native_first():
    rows = [
        row("Ruf 0171 2345678 an", accent="Türkisch Deutsch"),
        row("Der Himmel ist blau"),
        row("Am 5. Mai in Berlin", accent=""),
        row("Am 3. Mai in Berlin", accent="Österreichisches Deutsch"),
        row("Am 4. Mai in Berlin", up=1, down=3),
    ]
    sentences = [r["sentence"] for r in select_samples(rows, 10)]
    assert sentences == [
        "Am 3. Mai in Berlin",
        "Am 5. Mai in Berlin",
        "Ruf 0171 2345678 an",
    ]


def test_non_native_share_capped():
    rows = [row(f"Zeile {i} mit Nummer", accent="Türkisch Deutsch") for i in range(50)]
    assert len(select_samples(rows, 10)) == 1


def test_pii_without_digits_kept():
    picked = select_samples([row("Schreib an max@example.com")], 5)
    assert len(picked) == 1
