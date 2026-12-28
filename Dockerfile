FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir .

EXPOSE 8000

# Local default binds 127.0.0.1; the container exposes the LAN, so override here.
ENV STT_HOST=0.0.0.0 STT_PORT=8000

# Model weights are downloaded on first use; mount a volume to cache them.
CMD ["sh", "-c", "uvicorn local_german_stt.app:app --host ${STT_HOST} --port ${STT_PORT}"]
