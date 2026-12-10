.PHONY: logs validate-golden corpus mcp agent-eval redteam install up down ingest api ui test lint eval eval-full

install:
	pip install -e ".[ui,eval,dev]"

up:
	docker compose up -d db

down:
	docker compose down

ingest:
	python -m regrag.ingest.pipeline data/raw

api:
	uvicorn regrag.api.main:app --reload

ui:
	REGRAG_API=http://localhost:8000 chainlit run ui/app.py --port 8001

test:
	pytest -q

lint:
	ruff check src tests evals ui && mypy src --ignore-missing-imports

eval:
	python evals/run_eval.py --limit 30

eval-full:
	python evals/run_eval.py --ragas

corpus:
	python scripts/download_corpus.py

mcp:
	python -m regrag.mcp_server

agent-eval:
	python evals/agent_eval.py

redteam:
	python evals/redteam_eval.py

logs:
	python scripts/make_synthetic_logs.py

validate-golden:
	python evals/validate_golden.py
