# One image, three roles: API (uvicorn), ingestion worker (arq) and UI (streamlit) - chosen by `command:`.
FROM python:3.11-slim

ARG INSTALL_OCR=true
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/data/hf DATA_DIR=/app/data API_WORKERS=1
WORKDIR /app

# Tesseract for automatic OCR of scanned pages (~40 MB). Disable with --build-arg INSTALL_OCR=false.
RUN if [ "$INSTALL_OCR" = "true" ]; then \
      apt-get update && apt-get install -y --no-install-recommends tesseract-ocr \
      && rm -rf /var/lib/apt/lists/*; \
    fi

# CPU-only torch keeps the image small (no multi-GB CUDA libraries)
RUN pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt requirements-ocr.txt ./
RUN pip install -r requirements.txt && \
    if [ "$INSTALL_OCR" = "true" ]; then pip install -r requirements-ocr.txt; fi

COPY . .
RUN useradd -m -u 1000 app && mkdir -p /app/data && chown -R app:app /app
USER app

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

# API_WORKERS > 1 needs REDIS_URL + VECTOR_BACKEND=chroma_http: the app refuses to start otherwise.
CMD ["sh", "-c", "exec uvicorn enterprise_rag.api.main:app --host 0.0.0.0 --port 8000 --workers ${API_WORKERS} --proxy-headers"]
