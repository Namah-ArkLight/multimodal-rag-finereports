# CPU image by default (hashing embedder + extractive generator, for demos and CI).
# GPU image:  docker build --build-arg EXTRAS=api,gpu -t mmrag:gpu .
#             docker run --gpus all -e MMRAG_EMBEDDER=colqwen2 -e MMRAG_GENERATOR=qwen_vl ...
FROM python:3.11-slim

ARG EXTRAS=api
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models MMRAG_DATA_DIR=/data

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[${EXTRAS}]"

RUN useradd --create-home --uid 1000 app && mkdir -p /data /models && chown -R app /data /models
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "mmrag.api:app", "--host", "0.0.0.0", "--port", "8000"]
