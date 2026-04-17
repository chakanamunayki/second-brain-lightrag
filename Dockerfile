FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    "lightrag-hku>=1.4.13" \
    "litellm>=1.82.0" \
    "fastapi>=0.110.0" \
    "uvicorn>=0.29.0" \
    "httpx>=0.28.0" \
    "pydantic>=2.0.0" \
    "numpy>=1.26.0"

COPY server.py .

ENV TIKTOKEN_CACHE_DIR=/root/.tiktoken
ENV STORAGE_ROOT=/data/rag_storage
ENV PORT=8002

EXPOSE 8002

CMD ["python", "server.py"]
