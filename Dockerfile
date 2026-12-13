FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface TOKENIZERS_PARALLELISM=false
# Create the runtime user first so files can be copied in already owned by it:
# a later `chown -R` would duplicate every file (models included) in a new layer.
RUN useradd -m app && mkdir -p /app/.cache && chown app /app /app/.cache
WORKDIR /app
COPY --chown=app:app pyproject.toml README.md ./
COPY --chown=app:app src ./src
COPY --chown=app:app prompts ./prompts
COPY --chown=app:app db ./db
COPY --chown=app:app data ./data
# CPU-only torch first: the default Linux wheel pulls ~5-7 GB of CUDA libraries
# that minikube and CPU nodes never use. sentence-transformers then reuses it.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
# Editable install so prompts/ and data/ resolve relative to the source tree
RUN pip install -e ".[ml,ui,ops,openai]"
USER app
# Bake the embedding + reranker models into the image so pods start without downloading
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('BAAI/bge-reranker-v2-m3')"
COPY --chown=app:app ui ./ui
COPY --chown=app:app evals ./evals
COPY --chown=app:app scripts ./scripts
# Release names and the commit for tracing a version back (images have no .git). Last, so they
# never bust the cache above.
# docker build --build-arg GIT_SHA=$(git rev-parse --short HEAD) -t automind:local .
COPY --chown=app:app releases.json ./
ARG GIT_SHA=unknown
ENV GIT_SHA=$GIT_SHA
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["uvicorn", "automind.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
