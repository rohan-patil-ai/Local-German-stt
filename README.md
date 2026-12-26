# Local-German-stt

Self-hosted German speech-to-text with PII redaction, containerised, deployed on Kubernetes, with CI eval gates and MCP tools.

**Status:** week 1 — Whisper `small` baseline, FastAPI (web UI + API), regex redaction, pytest suite, Dockerfile, MLX-tune fine-tune scaffold.

## Pipeline

audio → voice-activity detection → pretrained Whisper → German text → PII redaction (names, IBAN, phone, address) → output

## Planned interfaces

| Endpoint / command | Input | Output |
|:---|:---|:---|
| `POST /transcribe` | multipart audio | `{text, redacted_text, entities, duration_s, asr_s, rtf}` |
| `POST /redact` | `{text}` JSON | `{redacted_text, entities}` |
| `WS /ws/transcribe` | streamed 16 kHz float32 PCM | live `{text, redacted_text, entities, duration_s}` |
| `GET /healthz` | — | health status |
| `local-german-stt transcribe <file>` | audio file | text + segments + timings |

## Numbers (filled as measured on an M2, CPU-only)

| What | Value |
|:---|:---|
| WER / CER on German eval set (Whisper `small`) | pending Common Voice `de` test[:100] |
| WER / CER (Whisper `large-v3-turbo`) | pending |
| Speed relative to real time (RTF) | ~0.02 (`small`, CPU int8, 10 s clip, RTF = asr_s / duration_s) |
| PII precision / recall per entity type | pending labelled set |
| Redaction recall on ASR text vs clean text | pending |
| Latency p50 / p95 | pending |
| Image size | pending `docker build` |
| Cost per audio hour | pending |

## Roadmap (~8 h/week, thesis first)

| Week | Ship |
|:---|:---|
| 1 | repo, Whisper `small` baseline, FastAPI, Docker (expect ~10–12 h with tooling setup) |
| 2 | Compose, tests, CI, WER harness; compare `large-v3-turbo` |
| 3 | local Kubernetes (kind/k3d): probes, limits, autoscaling, rolling update |
| 4 | PII rules + evaluation; compare rules vs Presidio |
| 5 | PyTorch token-classification model for PII (plain training loop) |
| 6 | Prometheus/Grafana, autoscaling under load, failure drills |
| 7 | AWS Free plan: S3, ECR, k3s on one small Graviton EC2 instance, budget alerts, destroy same day |
| 8 | MCP server (`transcribe`, `redact`) and write-up |

Cut lines if time runs out: MCP first, then AWS (keep local Kubernetes), never Docker, CI or evaluation.

## Development

```bash
uv python install 3.12
uv sync --extra dev
uv run pytest
uv run uvicorn local_german_stt.app:app --reload   # site at http://localhost:8000
```

Docker:

```bash
docker build -t local-german-stt .
docker run -p 8000:8000 local-german-stt
```

## Fine-tune (Apple Silicon, MLX)

`train.py` LoRA-fine-tunes Whisper `small` on Common Voice `de`. Common Voice is
gated: accept the dataset terms on Hugging Face and set `HF_TOKEN` first.

```bash
export HF_TOKEN=...                                   # after accepting common_voice_16_0 terms
uv sync --extra train
uv run python -m local_german_stt.train --num-samples 2000 --max-steps 500
uv run python -m local_german_stt.train --eval              # WER on test[:100]
```

## Deutsch

Selbst gehostete deutsche Spracherkennung mit Schwärzung personenbezogener Daten (PII). Gebaut mit Whisper, FastAPI, Docker und Kubernetes.
