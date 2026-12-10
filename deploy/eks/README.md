# Deploying AutoMind on AWS EKS

| Piece | AWS service |
|---|---|
| Cluster | EKS (`cluster.yaml`, eksctl), managed node group, IRSA via OIDC |
| Postgres + pgvector | Amazon RDS for PostgreSQL 16 with the `vector` extension (`CREATE EXTENSION vector;`) |
| Images | ECR (`automind` repository) |
| Secrets | AWS Secrets Manager → External Secrets Operator → `automind-secrets` |
| Ingress | AWS Load Balancer Controller → ALB (`ingress.yaml`), ACM certificate |
| Metrics | Amazon Managed Prometheus + Managed Grafana, or kube-prometheus-stack (`../k8s/servicemonitor.yaml`) |
| Experiment tracking | MLflow on EKS with RDS backend and S3 artifacts |

```bash
eksctl create cluster -f deploy/eks/cluster.yaml
aws ecr create-repository --repository-name automind
docker build -t $ECR/automind:$(git rev-parse --short HEAD) . && docker push $ECR/automind:$(git rev-parse --short HEAD)
psql "$RDS_URL" -f db/schema.sql                    # creates tables, indexes and the read-only role
kubectl apply -f deploy/k8s/namespace.yaml -f deploy/k8s/configmap.yaml -f deploy/k8s/secret.yaml
kubectl apply -f deploy/k8s/ingest-job.yaml && kubectl -n automind wait --for=condition=complete job/automind-ingest
kubectl apply -f deploy/k8s/api.yaml -f deploy/k8s/ui.yaml -f deploy/eks/ingress.yaml
```

Notes

- The API pod loads the embedding model and the cross-encoder reranker in-process (about 2.5 GB RAM). At higher
  traffic move the reranker to its own GPU deployment, or call a managed reranker, and keep the API pods small.
- The ALB idle timeout is raised to 120 s so server-sent events from `/agent` are not cut off.
- `automind_reader` is the only role the SQL tool uses: SELECT on `vehicles` and `reviews`, read-only transactions,
  3 s statement timeout. Keep the RDS master credentials out of the app secret in production; give the API
  a login role that can only `SET ROLE automind_reader` plus write `agent_runs`, `agent_spans`, `feedback`, `user_memory`.
