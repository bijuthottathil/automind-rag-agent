#!/usr/bin/env bash
# MLflow tracking server on the Mac, backed by Postgres in Docker (compose service mlflow-db).
#   scripts/mlflow_local.sh          start (in the background), then http://localhost:5001
#   scripts/mlflow_local.sh stop
#   scripts/mlflow_local.sh status
#   MLFLOW_JOBS=false scripts/mlflow_local.sh   start without server-side jobs (UI judges)
set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${MLFLOW_PORT:-5001}"
HOME_DIR="${MLFLOW_LOCAL_HOME:-$HOME/.mlflow}"
DB_URI="${MLFLOW_BACKEND_URI:-postgresql+psycopg2://mlflow:mlflow-dev-only@localhost:5434/mlflow}"
PIDFILE="$HOME_DIR/server.pid"
LOG="$HOME_DIR/logs/server.log"

running() { [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

case "${1:-start}" in
  stop)
    if running; then kill "$(cat "$PIDFILE")"; rm -f "$PIDFILE"; echo "stopped"; else echo "not running"; fi
    ;;
  status)
    if running; then echo "running (pid $(cat "$PIDFILE")) on http://localhost:$PORT"; else echo "not running"; fi
    ;;
  start)
    if running; then echo "already running (pid $(cat "$PIDFILE")) on http://localhost:$PORT"; exit 0; fi
    mkdir -p "$HOME_DIR/artifacts" "$HOME_DIR/logs"
    # UI judges call the LLM from this server: pass the provider keys from .env (only those).
    if [[ -f .env ]]; then
      while IFS='=' read -r k v; do
        [[ -z "${!k:-}" ]] && export "$k=$v"
      done < <(grep -E '^(OPENAI_API_KEY|ANTHROPIC_API_KEY)=' .env)
    fi
    docker compose up -d --wait mlflow-db
    # Server-side jobs (huey consumers, one batch per CPU) back the MLflow UI's judge / evaluate
    # actions. On by default here: the Mac has the memory (~2 GiB, hundreds of processes on 14
    # cores). MLFLOW_JOBS=false turns them off. Off in minikube, where they get OOMKilled.
    # host.minikube.internal: pods in minikube reach this server through Docker Desktop.
    MLFLOW_SERVER_ENABLE_JOB_EXECUTION="${MLFLOW_JOBS:-true}" MLFLOW_DISABLE_AGENT_HINT=1 \
      nohup .venv/bin/mlflow server --host 127.0.0.1 --port "$PORT" --workers 2 \
        --backend-store-uri "$DB_URI" \
        --serve-artifacts --artifacts-destination "$HOME_DIR/artifacts" \
        --allowed-hosts "localhost,localhost:*,127.0.0.1,127.0.0.1:*,host.minikube.internal:*,host.docker.internal:*" \
        >>"$LOG" 2>&1 &
    echo $! >"$PIDFILE"
    for _ in $(seq 1 60); do
      if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
        echo "MLflow up on http://localhost:$PORT (pid $(cat "$PIDFILE"), log $LOG)"; exit 0
      fi
      running || { echo "MLflow exited; see $LOG"; tail -20 "$LOG"; exit 1; }
      sleep 2
    done
    echo "MLflow did not answer /health in 120s; see $LOG"; exit 1
    ;;
  *) echo "usage: $0 [start|stop|status]"; exit 2 ;;
esac
