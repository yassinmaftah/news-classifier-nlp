FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

ARG ENABLE_GPU=false

RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    if [ "$ENABLE_GPU" = "true" ]; then \
        pip install "tensorflow[and-cuda]==2.19.0"; \
    fi && \
    pip check

COPY . .

EXPOSE 8888 8501
