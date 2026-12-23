STEP ?= 1

.PHONY: eval-mlflow eval-mlflow-broken heldout eval-heldout eval-check eval-compare scorecard eval-quick review eks-up eks-down eks-check baseline improve install data golden up down db-schema load ingest api ui mcp test lint validate-golden ladder eval eval-broken suspects eval-full agent-eval redteam lab release version

PY ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python)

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
	$(PY) evals/validate_golden.py evals/heldout.jsonl

baseline:          ## naive RAG scorecard against the gates: expect FAIL
	$(PY) evals/retrieval_ladder.py --step 0

improve:           ## apply improvement steps 1..STEP and score: make improve STEP=3
	$(PY) evals/retrieval_ladder.py --step $(STEP)

ladder:            ## retrieval experiment ladder, no LLM needed, logged to MLflow
	$(PY) evals/retrieval_ladder.py

eval-local:        ## end-to-end eval on a free local model (Ollama), no API key
	LLM_PROVIDER=ollama $(PY) evals/run_eval.py --limit 30 --name local

eval:              ## end-to-end on the full golden set: the evidence for a release (billed)
	$(PY) evals/run_eval.py --name full

IDS ?= 053|088|229|243|260|319|320|10[3-9]|110
eval-check:        ## only a few questions, then what missed: make eval-check IDS="053|088" (billed)
	@grep -E '"id": "q($(IDS))"' evals/golden.jsonl > /tmp/automind-check.jsonl
	-MLFLOW_TRACKING_URI=sqlite:////tmp/automind-check.db $(PY) evals/run_eval.py --golden /tmp/automind-check.jsonl --name check
	$(PY) evals/suspects.py

eval-compare:      ## after a second `make eval` today: what missed, and the scorecard against the first
	$(PY) evals/suspects.py $$(ls evals/reports/*-full.json | tail -1)
	$(PY) evals/scorecard.py --candidate $$(ls evals/reports/*-full.json | tail -1) --baseline $$(ls evals/reports/*-full.prev.json | tail -1)

heldout:           ## rebuild the held-out set (customer-style questions; labels from project data)
	$(PY) scripts/build_heldout.py

eval-heldout:      ## held-out questions: scores only, never registers, never tune on its answers (billed)
	-$(PY) evals/run_eval.py --golden evals/heldout.jsonl --name heldout --no-register

eval-quick:        ## 30-question smoke check while developing; too small to prove a gate (billed)
	$(PY) evals/run_eval.py --limit 30 --name quick

review:            ## a person confirms golden labels, most debatable first (ARGS="--status")
	$(PY) evals/review.py $(ARGS)

eval-broken:       ## negative test: wrong ground truth in 13 sampled questions, gates must FAIL
	$(PY) evals/run_eval.py --limit 30 --golden evals/golden_broken.jsonl --name e2e-broken

eval-mlflow:       ## 30 questions scored by MLflow's own judges next to ours; report only (billed)
	$(PY) evals/mlflow_eval.py --name fixed

eval-mlflow-broken: ## the same with the broken answer key: correctness must drop (billed)
	$(PY) evals/mlflow_eval.py --name broken --golden evals/golden_broken.jsonl

suspects:          ## questions that missed a check in the latest eval, golden-vs-app blame
	$(PY) evals/suspects.py $(or $(REPORT),latest) $(GOLDEN)

scorecard:         ## how strong is the evidence behind the latest eval? (no LLM)
	$(PY) evals/scorecard.py $(if $(REPORT),--candidate $(REPORT)) $(if $(BASELINE),--baseline $(BASELINE)) $(if $(CONTROL),--control $(CONTROL))

eval-full:         ## full golden set + query-rewrite rung
	$(PY) evals/run_eval.py --name full && $(PY) evals/retrieval_ladder.py --with-llm --router

agent-eval:
	$(PY) evals/agent_eval.py

redteam:
	$(PY) evals/redteam_eval.py

lab:
	$(PY) labs/01_tokens_and_effort.py

eks-up:            ## low-cost EKS demo stack (asks first; ~$0.25/hour until eks-down)
	deploy/eks/demo/up.sh

eks-down:          ## delete the EKS demo stack and audit for anything still billing
	deploy/eks/demo/teardown.sh

eks-check:         ## audit only: is anything from the EKS demo left?
	deploy/eks/demo/teardown.sh --check
