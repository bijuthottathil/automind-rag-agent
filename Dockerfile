FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface TOKENIZERS_PARALLELISM=false
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY prompts ./prompts
COPY db ./db
COPY data ./data
# Editable install so prompts/ and data/ resolve relative to the source tree
RUN pip install -e ".[ml,ui,ops]"
# Bake the embedding + reranker models into the image so pods start without downloading
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('BAAI/bge-reranker-v2-m3')"
COPY ui ./ui
COPY evals ./evals
COPY scripts ./scripts
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["uvicorn", "automind.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
