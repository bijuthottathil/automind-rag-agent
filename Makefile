STEP ?= 1

.PHONY: eks-up eks-down eks-check baseline improve install data golden up down db-schema load ingest api ui mcp test lint validate-golden ladder eval eval-broken suspects eval-full agent-eval redteam lab release version

PY ?= python

install:
	pip install -e ".[ml,ui,eval,ops,openai,dev]"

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
	psql "$$DATABASE_URL" -q -f db/schema.sql   # idempotent: applies new tables/columns
	$(PY) -m automind.ingest.pipeline
	psql "$$DATABASE_URL" -c "CREATE SCHEMA IF NOT EXISTS naive"
	PGOPTIONS="-c search_path=naive,public" psql "$$DATABASE_URL" -q -f db/schema.sql
	DB_SCHEMA=naive CHUNK_STRATEGY=fixed $(PY) -m automind.ingest.pipeline

release:           ## name the current configuration: make release VERSION=2 -> automind-Version2
	@test -n "$(VERSION)" || (echo "usage: make release VERSION=2" && exit 1)
	$(PY) -m automind.versioning release $(VERSION)

version:           ## show the running configuration's name (automind-VersionN or -dev-<hash>)
	$(PY) -m automind.versioning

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

eval-broken:       ## negative test: wrong ground truth in 13 sampled questions, gates must FAIL
	$(PY) evals/run_eval.py --limit 30 --golden evals/golden_broken.jsonl --name e2e-broken

suspects:          ## questions that missed a check in the latest eval, golden-vs-app blame
	$(PY) evals/suspects.py $(or $(REPORT),latest) $(GOLDEN)

eval-full:         ## full golden set + query-rewrite rung
	$(PY) evals/run_eval.py && $(PY) evals/retrieval_ladder.py --with-llm --router

agent-eval:
	$(PY) evals/agent_eval.py

redteam:
	$(PY) evals/redteam_eval.py

lab:
	$(PY) labs/01_tokens_and_effort.py

eks-up:            ## low-cost EKS demo stack (asks first; ~$0.27/hour until eks-down)
	deploy/eks/demo/up.sh

eks-down:          ## delete the EKS demo stack and audit for anything still billing
	deploy/eks/demo/teardown.sh

eks-check:         ## audit only: is anything from the EKS demo left?
	deploy/eks/demo/teardown.sh --check
