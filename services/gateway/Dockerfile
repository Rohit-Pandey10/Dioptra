FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV OMP_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir -e . \
    && pip install --no-cache-dir numpy lightgbm onnxruntime transformers

COPY core/ core/
COPY services/ services/

EXPOSE 8000

CMD ["sh", "-c", "uvicorn services.gateway.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
