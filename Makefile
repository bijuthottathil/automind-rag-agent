STEP ?= 1

.PHONY: baseline improve install data golden up down db-schema load ingest api ui mcp test lint validate-golden ladder eval eval-full agent-eval redteam lab

PY ?= python

install:
	pip install -e ".[ml,ui,eval,ops,dev]"

data:              ## regenerate the synthetic dealership dataset (fixed seed)
	$(PY) scripts/make_synthetic_data.py

golden:            ## rebuild golden, agent and red-team sets from the ground truth
	$(PY) scripts/build_golden.py && $(PY) evals/validate_golden.py

up:
	docker compose up -d db

down:
	docker compose down

load:              ## structured pipeline: inventory + reviews -> Postgres, review summaries
	$(PY) -m automind.ingest.structured

ingest: load       ## document pipeline: section chunks (public) + naive chunks (ladder baseline)
	$(PY) -m automind.ingest.pipeline
	psql "$$DATABASE_URL" -c "CREATE SCHEMA IF NOT EXISTS naive"
	PGOPTIONS="-c search_path=naive,public" psql "$$DATABASE_URL" -q -f db/schema.sql
	DB_SCHEMA=naive CHUNK_STRATEGY=fixed $(PY) -m automind.ingest.pipeline

api:
	uvicorn automind.api.main:app --reload

ui:
	AUTOMIND_API=http://localhost:8000 streamlit run ui/app.py

mcp:
	$(PY) -m automind.mcp_server

test:
	pytest -q

lint:
	ruff check src tests evals scripts ui labs && mypy src --ignore-missing-imports

validate-golden:
	$(PY) evals/validate_golden.py

baseline:          ## naive RAG scorecard against the gates: expect FAIL
	$(PY) evals/retrieval_ladder.py --step 0

improve:           ## apply improvement steps 1..STEP and score: make improve STEP=3
	$(PY) evals/retrieval_ladder.py --step $(STEP)

ladder:            ## retrieval experiment ladder, no LLM needed, logged to MLflow
	$(PY) evals/retrieval_ladder.py

eval-local:        ## end-to-end eval on a free local model (Ollama), no API key
	LLM_PROVIDER=ollama $(PY) evals/run_eval.py --limit 30 --name local

eval:              ## end-to-end PR gate on a stratified 30-question sample
	$(PY) evals/run_eval.py --limit 30

eval-full:         ## full golden set + query-rewrite rung
	$(PY) evals/run_eval.py && $(PY) evals/retrieval_ladder.py --with-llm --router

agent-eval:
	$(PY) evals/agent_eval.py

redteam:
	$(PY) evals/redteam_eval.py

lab:
	$(PY) labs/01_tokens_and_effort.py
