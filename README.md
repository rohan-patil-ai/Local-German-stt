# Local-German-stt

Self-hosted German speech-to-text that redacts personal data before you read the transcript.
Audio never leaves the machine: Whisper runs locally, and the web UI shows the transcript
next to a redacted version with every detected entity listed.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/rohan-patil-ai/Local-German-stt/blob/main/LICENSE)
[![CI](https://github.com/rohan-patil-ai/Local-German-stt/actions/workflows/ci.yml/badge.svg)](https://github.com/rohan-patil-ai/Local-German-stt/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/local-german-stt)](https://pypi.org/project/local-german-stt/)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab.svg)](https://github.com/rohan-patil-ai/Local-German-stt/blob/main/pyproject.toml)

![Local-German-stt web UI](https://raw.githubusercontent.com/rohan-patil-ai/Local-German-stt/main/screenshot.png)

<sub>Sample recording: one phone number, one email and one street address, fully redacted.</sub>

## What it does

- **Transcribes German audio locally** with `faster-whisper` (`small`, CPU int8) — record in
  the browser, drop a file, or call the API.
- **Redacts personal data** with rules tuned for what ASR actually writes: IBAN, email,
  phone, postcode + city, street address.
- **Lets you fix the transcript.** Edit any word in place; the server re-redacts on every
  edit, so a word Whisper got wrong can still be caught.

## Quick start

```bash
docker build -t local-german-stt .
docker run -d --name local-german-stt -p 8000:8000 \
  -v stt-model-cache:/root/.cache/huggingface \
  local-german-stt
# open http://localhost:8000
```

With a token (recommended on any network):

```bash
docker run -d --name local-german-stt -p 8000:8000 -e STT_TOKEN=changeme \
  -v stt-model-cache:/root/.cache/huggingface local-german-stt
curl -sS -H "Authorization: Bearer changeme" http://localhost:8000/healthz
```

Or pull the published image instead of building:

```bash
docker run -d --name local-german-stt -p 8000:8000 \
  -v stt-model-cache:/root/.cache/huggingface \
  ghcr.io/rohan-patil-ai/local-german-stt:latest
```

The first transcription downloads Whisper `small` (~500 MB) into the volume; after that the
container runs offline. Port 8000 busy? Use `-p 8001:8000`.

Local run:

```bash
uv sync --extra dev
uv run run.py                # http://127.0.0.1:8000
```

From PyPI (no clone):

```bash
pip install local-german-stt
local-german-stt transcribe aufnahme.wav     # CLI
uvicorn local_german_stt.app:app             # web UI + API on http://127.0.0.1:8000
```

## API

| Endpoint / command | Input | Output |
|:---|:---|:---|
| `POST /transcribe` | multipart audio | `{text, redacted_text, entities, duration_s, asr_s, rtf, language}` |
| `POST /redact` | `{"text": "..."}` | `{redacted_text, entities}` |
| `WS /ws/transcribe` | streamed 16 kHz mono float32 PCM | `{text, redacted_text, entities, duration_s}` per chunk |
| `GET /healthz` | — | `{"status": "ok"}` |
| `local-german-stt transcribe <file>` | audio file | transcript, redaction, timings |

```bash
curl -sS -F "file=@aufnahme.wav" http://localhost:8000/transcribe
curl -sS -X POST http://localhost:8000/redact \
  -H 'Content-Type: application/json' \
  -d '{"text": "Meine Nummer ist 0171-23456789."}'
```

Each entity is `{"label", "start", "end", "value"}`; `redacted_text` replaces every entity
with `[LABEL]`. The web UI keeps the transcript editable and re-checks it through
`POST /redact` as you type.

## Redaction rules

| Label | Matches | Example |
|:---|:---|:---|
| `IBAN` | `DE` + 2 check digits + 18 alphanumerics, spaces allowed | `DE89 3704 0044 0532 0130 00` |
| `EMAIL` | plain address, spoken `at`, and the `@`-less form ASR writes | `max@example.com`, `max at gmail.com`, `maxmustermanngmail.com` |
| `PHONE` | `+49` / `0` prefixes and the grouped digits Whisper writes | `0171-23456789`, `1-5-5-1-0-8-3-0-3-4` |
| `PLZ` | 5-digit postcode followed by a city | `10115 Berlin` |
| `ADDRESS` | street suffix plus optional house number and city | `Kriegelscheinerstraße 14 München` |

Overlaps resolve leftmost-longest, so an IBAN is never also reported as a phone number.

### Limits

- Regex rules, not a model: **a first name on its own is not redacted** (roadmap: token
  classification).
- Tuned for German conventions. A bare 9–15 digit number counts as a phone number, so some
  reference numbers are over-redacted — false positives are cheaper than leaks.
- **Authentication:** set `STT_TOKEN` and every endpoint/socket requires it
  (`Authorization: Bearer <token>` over HTTP, `?token=` on the WebSocket). Without it the app
  rejects unauthenticated requests and rate-limits at 60 req/min per client IP.
- Default bind is `127.0.0.1`; Docker uses `0.0.0.0` — set `STT_TOKEN` before exposing it on a
  network.
- **Not a compliance tool.** Treat the output as a first pass that a human still checks.

## Measurements (M2, CPU-only)

| What | Value |
|:---|:---|
| RTF (`small`, int8, 10 s clip; RTF = `asr_s` / `duration_s`) | ~0.02 |
| WER / CER, `small` and `large-v3-turbo` | pending — Common Voice `de` test[:100] via `train.py --eval` |
| PII precision / recall per entity type | pending — needs a labelled set |
| Latency p50 / p95, image size, cost per audio hour | pending |

## Roadmap (~8 h/week, side project)

| Week | Ship |
|:---|:---|
| 1 | Whisper `small` baseline, FastAPI + web UI, regex redaction, Docker — done |
| 2 | Compose, CI, WER harness; compare `large-v3-turbo` |
| 3 | local Kubernetes (kind/k3d): probes, limits, autoscaling, rolling update |
| 4 | PII rules + evaluation; compare rules vs Presidio |
| 5 | token-classification model for PII, first names included |
| 6 | Prometheus/Grafana, autoscaling under load, failure drills |
| 7 | AWS Free plan: S3, ECR, k3s on one small Graviton EC2 instance, budget alerts, destroy same day |
| 8 | MCP server (`transcribe`, `redact`) and write-up |

Cut lines if time runs out: MCP first, then AWS (keep local Kubernetes), never Docker, CI or evaluation.

## Development

```bash
uv sync --extra dev
uv run pytest -q
uv run ruff check src tests
uv run run.py                                       # opens http://127.0.0.1:8000
uv run uvicorn local_german_stt.app:app --reload    # same, with auto-reload
```

`start.command` (double-click in Finder) and `run.py` do the same as `uv run run.py`;
`chmod +x start.command` once if Finder refuses to run it. Pass a port with `uv run run.py 8001`.

Docker notes: the image installs runtime deps only (`datasets`, `transformers`, `jiwer` are
the `train` extra, so they stay out). Weights live in the `stt-model-cache` volume, so
`docker rm -f local-german-stt` and a fresh `docker run` keep them. After changing code:

```bash
docker build -t local-german-stt .
docker rm -f local-german-stt && docker run -d --name local-german-stt -p 8000:8000 \
  -v stt-model-cache:/root/.cache/huggingface local-german-stt
docker logs -f local-german-stt
```

Layout:

```
src/local_german_stt/
  app.py       FastAPI app: routes, WebSocket, static UI
  asr.py       faster-whisper wrapper, model cache, timings
  redact.py    PII rules and overlap resolution
  cli.py       `local-german-stt transcribe <file>`
  train.py     MLX LoRA fine-tune and WER eval (train extra)
  static/index.html   single-file web UI, no build step
tests/         pytest: redaction rules, API, training sample
```

## Fine-tune (Apple Silicon, MLX)

`train.py` LoRA-fine-tunes Whisper `small` on Common Voice `de`, read streaming from
the ungated mirror `fixie-ai/common_voice_17_0` (official Common Voice now lives on
Mozilla Data Collective). The sample is filtered to validated clips whose sentence
has a number or a PII match, native German accents first, non-native at most 10%.

```bash
uv sync --extra train
uv run python -m local_german_stt.train --num-samples 2000 --max-steps 500
uv run python -m local_german_stt.train --eval              # WER on test[:100]
```

## License

MIT — see [LICENSE](https://github.com/rohan-patil-ai/Local-German-stt/blob/main/LICENSE).

## Deutsch

Selbst gehostete deutsche Spracherkennung mit Schwärzung personenbezogener Daten (PII):
Whisper läuft lokal, die Oberfläche zeigt das Transkript neben der geschwärzten Fassung, und
jede Korrektur im Transkript löst eine neue Prüfung aus. Erkannt werden IBAN, E-Mail,
Telefonnummer, Postleitzahl + Ort und Straßenadresse. Kein Compliance-Werkzeug — die Ausgabe
ist ein erster Durchlauf, den ein Mensch prüft.
