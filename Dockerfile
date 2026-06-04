# ============================================================
# neuro-trainee Dockerfile
# Base: Python 3.12-slim + uv
# ============================================================
FROM python:3.12-slim AS base

# Системные зависимости для PDF, OCR и lxml
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    tesseract-ocr \
    tesseract-ocr-rus \
    tesseract-ocr-eng \
    libxml2 \
    libxslt1.1 \
    libssl-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ============================================================
# Builder stage — устанавливаем Python-зависимости
# ============================================================
FROM base AS builder

WORKDIR /build

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ============================================================
# Final stage
# ============================================================
FROM base AS final

# Копируем установленные пакеты из builder
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

WORKDIR /app

# Копируем исходный код
COPY core/ ./core/
COPY skills/ ./skills/
COPY api/ ./api/
COPY main.py .
COPY librarian/ ./librarian/
COPY relation_ontology.json .
COPY examples/ ./examples/

# Создаём папки для данных
RUN mkdir -p /app/books /app/logs

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV NEO4J_URI=bolt://neo4j:7687
ENV NEO4J_USER=neo4j
ENV NEO4J_PASS=password123

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/status || exit 1

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
