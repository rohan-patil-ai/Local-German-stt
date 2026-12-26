FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir .

EXPOSE 8000

# Model weights are downloaded on first use; mount a volume to cache them.
CMD ["uvicorn", "local_german_stt.app:app", "--host", "0.0.0.0", "--port", "8000"]
