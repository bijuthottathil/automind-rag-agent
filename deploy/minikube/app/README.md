# AutoMind on minikube

API, UI, ingest job and a pgvector Postgres in the `automind` namespace. MLflow is **not** in the
cluster: it runs on the Mac (`scripts/mlflow_local.sh`, Postgres in Docker) and pods reach it at
`http://host.minikube.internal:5001`. `deploy/k8s/` is the EKS shape (ECR image, RDS, 2+ replicas).

## Deploy

Start minikube for the app only (MLflow stays in Docker on the Mac). The pods request ~3 GiB, system
pods ~1 GiB, and the API can grow to 3 GiB. MLflow and its Postgres share Docker Desktop's memory
with minikube, so leave them ~1.5 GB: with Docker's default ~8 GB, 6 GB for minikube fits.

```bash
minikube start --driver=docker --cpus 6 --memory 6144 --disk-size 40g
```

The image is built on the Mac and loaded into the node, so the build's layers and cache stay out of
minikube's disk. If the node is short on space, `minikube ssh -- docker image prune -af` clears
images from other projects. CPUs and memory are fixed when the cluster is created; to resize,
`minikube delete` first, which **wipes the in-cluster volumes**.

```bash
scripts/mlflow_local.sh start                                    # MLflow on :5001
docker build --build-arg GIT_SHA=$(git rev-parse --short HEAD) -t automind:local . && docker save automind:local | minikube ssh --native-ssh=false -- docker load   # ~7 GB, CPU torch + models baked in

kubectl apply -f deploy/k8s/namespace.yaml
kubectl -n automind create serviceaccount automind
sed 's#http://mlflow.automind.svc:5000#http://host.minikube.internal:5001#' deploy/k8s/configmap.yaml | kubectl apply -f -

# Secret from .env, with the in-cluster database. MLFLOW_TRACKING_URI comes from the ConfigMap.
grep -vE '^\s*#|^\s*$|^(DATABASE_URL|MLFLOW_TRACKING_URI)=' .env > /tmp/automind.env
echo "DATABASE_URL=postgresql://automind:automind@automind-db.automind.svc:5432/automind" >> /tmp/automind.env
kubectl -n automind create secret generic automind-secrets --from-env-file=/tmp/automind.env && rm /tmp/automind.env

kubectl -n automind create configmap automind-schema --from-file=001_schema.sql=db/schema.sql
kubectl apply -f deploy/minikube/app/postgres.yaml
kubectl -n automind rollout status statefulset/automind-db

kubectl apply -f deploy/minikube/app/ingest-job.yaml
kubectl -n automind wait --for=condition=complete job/automind-ingest --timeout=20m

kubectl apply -f deploy/minikube/app/api.yaml -f deploy/minikube/app/ui.yaml
kubectl -n automind rollout status deploy/automind-api --timeout=10m
```

With `AUTH_REQUIRED=true` (the ConfigMap's default) every question needs an AutoMind API key. Issue
one for the UI and one per tester; keys live in the cluster's database:

```bash
kubectl -n automind create secret generic automind-ui-key \
  --from-literal=key=$(kubectl -n automind exec deploy/automind-api -- python -m automind.auth create --user ui --role staff 2>/dev/null)
kubectl -n automind rollout restart deploy/automind-ui
kubectl -n automind exec deploy/automind-api -- python -m automind.auth create --user alice --role customer
```

An existing database gets new tables with `kubectl -n automind exec -i automind-db-0 -- psql -U automind
-d automind < db/schema.sql` (idempotent), and parent sections with
`kubectl -n automind exec deploy/automind-api -- python -m automind.ingest.pipeline` (no re-embedding).

The secret's values win over the ConfigMap's for the same key (it is listed last in `envFrom`), so
`.env` decides the LLM provider and models.

## Open

```bash
kubectl -n automind port-forward svc/automind-api 8000:80   # http://localhost:8000/docs
kubectl -n automind port-forward svc/automind-ui  8501:80   # http://localhost:8501
```

## Change code

`minikube image load` keeps the old image when the tag already exists, so pods restart on the old
build. Stream the image into the node's Docker instead; the startup log line shows the version.

```bash
docker build --build-arg GIT_SHA=$(git rev-parse --short HEAD) -t automind:local . && docker save automind:local | minikube ssh --native-ssh=false -- docker load && kubectl -n automind rollout restart deploy/automind-api deploy/automind-ui
```

## Remove

```bash
kubectl delete ns automind          # app and its database volume
```

## Monitoring (Prometheus + Grafana)

```bash
deploy/minikube/monitoring/apply.sh                               # re-run after changing deploy/monitoring/
kubectl -n monitoring port-forward svc/grafana 3001:3000          # http://localhost:3001 (AutoMind AgentOps)
kubectl -n monitoring port-forward svc/prometheus 9090:9090       # http://localhost:9090 (targets, alerts)
```

Prometheus scrapes the API's `/metrics` and loads the SLO alert rules from `deploy/monitoring/alerts.yml`;
Grafana opens on the AutoMind AgentOps dashboard (requests, latency, cost, tokens, steps, answer cache
hit rate, guardrail findings). The same dashboard and rules run in docker compose. Metrics are kept on
the pod's disk, so they start empty after a restart.
