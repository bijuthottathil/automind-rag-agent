FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY prompts ./prompts
COPY data/logs ./data/logs
COPY data/sources.yaml ./data/sources.yaml
# Editable install so prompts/ and data/ resolve relative to the source tree
RUN pip install -e ".[ui]"
COPY ui ./ui
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["uvicorn", "regrag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
