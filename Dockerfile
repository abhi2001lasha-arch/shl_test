FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ANONYMIZED_TELEMETRY=false
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data ./data
COPY index ./index
COPY scripts ./scripts

EXPOSE 8000
# Shell form so $PORT expands at runtime (required by the SHL contract).
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
