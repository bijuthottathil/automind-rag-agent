#!/usr/bin/env bash
# Create the AutoMind DEMO stack on AWS: EKS (1 Graviton node, no NAT), Postgres 16 with
# pgvector in the cluster, ECR images, MLflow, the API and the UI. About 30-40 minutes, ~$0.25/hour
# while it runs.
#
#   deploy/eks/demo/up.sh                        # asks before creating anything
#   YES=1 deploy/eks/demo/up.sh                  # no prompt
#   PUBLIC_UI=1 deploy/eks/demo/up.sh            # also a public UI URL, open to your IP only
#   BUDGET_EMAIL=you@example.com deploy/eks/demo/up.sh   # also a $20 AWS Budget alert
#
# Re-running is safe: every step skips what already exists. Delete it all with teardown.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
CLUSTER=automind-demo
REGION="${AWS_REGION:-us-east-1}"
STATE="$ROOT/deploy/eks/.state"          # git-ignored: DB password and test keys
NS=automind
TAG="$(git rev-parse --short HEAD)$(git diff --quiet || echo -dirty)"

say() { printf '\n\033[1;34m== %s\033[0m\n' "$*"; }
die() { printf '\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- preflight
for t in aws eksctl kubectl docker openssl git; do
  command -v "$t" >/dev/null || die "$t is not installed"
done
[ -f .env ] || die ".env not found (the app's API keys come from it)"
docker info >/dev/null 2>&1 || die "Docker is not running"
ACCOUNT="$(aws sts get-caller-identity --query Account --output text 2>/dev/null)" \
  || die "AWS CLI is not signed in (aws configure / aws sso login)"
ECR="$ACCOUNT.dkr.ecr.$REGION.amazonaws.com"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT           # rendered config and the secret env file
sed "s/region: us-east-1/region: $REGION/" deploy/eks/demo/cluster.yaml > "$TMP/cluster.yaml"

cat <<EOF

AutoMind EKS demo -> AWS account ${ACCOUNT:0:4}******** in $REGION
  EKS control plane   \$0.10/h
  t4g.xlarge node     \$0.13/h
  disks, IP, ECR      ~\$0.02/h  (Postgres runs in the cluster)
  ---------------------------------
  about \$0.25/hour (~\$6/day). ${PUBLIC_UI:+Public UI load balancer +\$0.025/h.}
  Nothing stops billing until you run deploy/eks/demo/teardown.sh
EOF
if [ "${YES:-}" != 1 ]; then
  read -r -p "Create it? [y/N] " ok; [ "$ok" = y ] || [ "$ok" = Y ] || exit 1
fi
mkdir -p "$STATE"; chmod 700 "$STATE"

# ---------------------------------------------------------------- budget (optional, free)
if [ -n "${BUDGET_EMAIL:-}" ]; then
  say "AWS Budget alert at \$20 -> $BUDGET_EMAIL"
  aws budgets create-budget --account-id "$ACCOUNT" \
    --budget '{"BudgetName":"automind-demo","BudgetLimit":{"Amount":"20","Unit":"USD"},"TimeUnit":"MONTHLY","BudgetType":"COST"}' \
    --notifications-with-subscribers "[{\"Notification\":{\"NotificationType\":\"ACTUAL\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":50,\"ThresholdType\":\"PERCENTAGE\"},\"Subscribers\":[{\"SubscriptionType\":\"EMAIL\",\"Address\":\"$BUDGET_EMAIL\"}]}]" \
    2>/dev/null || echo "   (budget already exists)"
fi

# ---------------------------------------------------------------- images
say "ECR repositories and images (tag $TAG, linux/arm64)"
for repo in automind automind-mlflow; do
  aws ecr describe-repositories --region "$REGION" --repository-names "$repo" >/dev/null 2>&1 ||
    aws ecr create-repository --region "$REGION" --repository-name "$repo" \
      --tags Key=project,Value=automind-demo >/dev/null
done
aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$ECR" >/dev/null
if ! aws ecr describe-images --region "$REGION" --repository-name automind --image-ids imageTag="$TAG" >/dev/null 2>&1; then
  docker build --platform linux/arm64 --build-arg GIT_SHA="$TAG" -t "$ECR/automind:$TAG" .
  docker push "$ECR/automind:$TAG"
fi
if ! aws ecr describe-images --region "$REGION" --repository-name automind-mlflow --image-ids imageTag=3.18.1 >/dev/null 2>&1; then
  docker build --platform linux/arm64 -t "$ECR/automind-mlflow:3.18.1" deploy/minikube/mlflow
  docker push "$ECR/automind-mlflow:3.18.1"
fi
# The build leaves ~20 GB of cache that fills Docker Desktop's disk; the image is in ECR now.
docker builder prune -af >/dev/null 2>&1 || true

# ---------------------------------------------------------------- cluster
say "EKS cluster $CLUSTER (15-20 minutes on first run)"
if ! aws eks describe-cluster --region "$REGION" --name "$CLUSTER" >/dev/null 2>&1; then
  eksctl create cluster -f "$TMP/cluster.yaml"
fi
aws eks update-kubeconfig --region "$REGION" --name "$CLUSTER" --alias "$CLUSTER" >/dev/null
kubectl config use-context "$CLUSTER" >/dev/null

# ---------------------------------------------------------------- namespace, config, secrets
say "Namespace, config and secrets"
kubectl apply -f deploy/k8s/namespace.yaml >/dev/null
kubectl -n "$NS" get sa automind >/dev/null 2>&1 || kubectl -n "$NS" create sa automind >/dev/null
if [ ! -s "$STATE/db_password" ]; then
  openssl rand -hex 20 > "$STATE/db_password"; chmod 600 "$STATE/db_password"
fi
DB_PW="$(cat "$STATE/db_password")"
DB_HOST="automind-db.$NS.svc"
DB_URL="postgresql://automind:$DB_PW@$DB_HOST:5432/automind"
kubectl apply -f deploy/k8s/configmap.yaml >/dev/null      # MLflow at mlflow.automind.svc:5000
# The app's keys and model settings from .env. Drop the local database, local MLflow and anything
# pointing at localhost (e.g. a local LiteLLM gateway): pods cannot reach your Mac.
ENVF="$TMP/automind.env"
grep -vE '^\s*#|^\s*$|^(DATABASE_URL|MLFLOW_TRACKING_URI)=' .env | grep -vE 'localhost|127\.0\.0\.1|host\.minikube' > "$ENVF" || true
dropped="$(grep -E '^[A-Z_]+=.*(localhost|127\.0\.0\.1|host\.minikube)' .env | cut -d= -f1 | tr '\n' ' ' || true)"
[ -n "$dropped" ] && echo "   not copied (points at your machine): $dropped"
echo "DATABASE_URL=$DB_URL" >> "$ENVF"
kubectl -n "$NS" create secret generic automind-secrets --from-env-file="$ENVF" \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null
kubectl -n "$NS" create secret generic automind-db --from-literal=password="$DB_PW" \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null
kubectl -n "$NS" create secret generic mlflow-backend \
  --from-literal=uri="postgresql+psycopg2://automind:$DB_PW@$DB_HOST:5432/mlflow" \
  --dry-run=client -o yaml | kubectl apply -f - >/dev/null

say "Postgres 16 + pgvector (in the cluster, on an EBS volume)"
kubectl apply -f deploy/eks/demo/postgres.yaml >/dev/null
kubectl -n "$NS" rollout status statefulset/automind-db --timeout=10m

say "Database schema (pgvector, tables, read-only role) and the MLflow database"
psql_pod() {  # run psql in the database pod: the database is not reachable from the internet
  kubectl -n "$NS" exec -i automind-db-0 -- psql -U automind -d automind -v ON_ERROR_STOP=1 -q "$@"
}
psql_pod -f - < db/schema.sql
printf "SELECT 'CREATE DATABASE mlflow' WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'mlflow')\\\\gexec\n" | psql_pod -f -

# ---------------------------------------------------------------- workloads
img() { sed "s#ACCOUNT.dkr.ecr.us-east-1.amazonaws.com/automind:latest#$ECR/automind:$TAG#" "$1"; }

say "MLflow"
sed "s#MLFLOW_IMAGE#$ECR/automind-mlflow:3.18.1#" deploy/eks/demo/mlflow.yaml | kubectl apply -f - >/dev/null

say "Ingest: inventory, reviews and document embeddings (5-10 minutes)"
if ! kubectl -n "$NS" get job automind-ingest >/dev/null 2>&1; then
  img deploy/k8s/ingest-job.yaml | kubectl apply -f - >/dev/null
fi
kubectl -n "$NS" wait --for=condition=complete job/automind-ingest --timeout=30m

say "API and UI"
# One node: a smaller CPU request and at most 2 API pods, so a rolling update still has room.
img deploy/k8s/api.yaml | sed -e 's/requests: { cpu: "1"/requests: { cpu: 500m/' -e 's/maxReplicas: 10/maxReplicas: 2/' |
  kubectl apply -f - >/dev/null
img deploy/k8s/ui.yaml | kubectl apply -f - >/dev/null
kubectl -n "$NS" rollout status deploy/automind-api --timeout=15m
kubectl -n "$NS" rollout status deploy/mlflow --timeout=5m

say "AutoMind API keys"
newkey() { kubectl -n "$NS" exec deploy/automind-api -- python -m automind.auth create --user "$1" --role "$2" 2>/dev/null; }
if ! kubectl -n "$NS" get secret automind-ui-key >/dev/null 2>&1; then
  kubectl -n "$NS" create secret generic automind-ui-key --from-literal=key="$(newkey ui staff)" >/dev/null
  kubectl -n "$NS" rollout restart deploy/automind-ui >/dev/null
fi
[ -s "$STATE/staff.key" ] || { newkey demo-staff staff > "$STATE/staff.key"; chmod 600 "$STATE/staff.key"; }
[ -s "$STATE/customer.key" ] || { newkey demo-customer customer > "$STATE/customer.key"; chmod 600 "$STATE/customer.key"; }
kubectl -n "$NS" rollout status deploy/automind-ui --timeout=5m

if [ "${PUBLIC_UI:-}" = 1 ]; then
  say "Public UI (your IP only)"
  MYIP="$(curl -s https://checkip.amazonaws.com)"
  sed "s#SOURCE_CIDR#$MYIP/32#" deploy/eks/demo/ui-public.yaml | kubectl apply -f - >/dev/null
  echo "   waiting for the load balancer address..."
  for _ in $(seq 60); do
    LB="$(kubectl -n "$NS" get svc automind-ui-public -o jsonpath='{.status.loadBalancer.ingress[0].hostname}' 2>/dev/null)"
    [ -n "$LB" ] && break; sleep 5
  done
  echo "   http://$LB   (DNS can take 2-3 minutes; reachable only from $MYIP)"
fi

cat <<EOF

$(printf '\033[1;32m')AutoMind is running on EKS.$(printf '\033[0m')
  kubectl -n $NS port-forward svc/automind-ui 8501:80     -> http://localhost:8501
  kubectl -n $NS port-forward svc/automind-api 8000:80    -> http://localhost:8000/docs
  kubectl -n $NS port-forward svc/mlflow 5001:5000        -> http://localhost:5001
  Test keys: $STATE/staff.key  $STATE/customer.key

  Billing ~\$0.25/hour. When you are done:  deploy/eks/demo/teardown.sh
EOF
