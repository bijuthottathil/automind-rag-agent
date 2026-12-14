# AutoMind on EKS: low-cost demo (for recording)

The cheapest real EKS setup that runs the whole stack. Create it, record, delete it.
The production layout (2+ nodes in private subnets, HTTPS ALB, External Secrets) is in `../`.

| Piece | Demo choice | Why |
|---|---|---|
| Cluster | EKS 1.33, **1× t4g.xlarge** (Graviton, 4 vCPU / 16 GiB) | arm64 builds natively on an Apple-silicon Mac; fits API + reranker, UI, MLflow |
| Network | public subnets, **no NAT gateway** | a NAT gateway alone is ~$33/month |
| Database | **RDS Postgres 16, db.t4g.micro**, pgvector, no public address, no backups | only the cluster's security group can reach it |
| Images | ECR `automind`, `automind-mlflow` | |
| MLflow | in the cluster; traces in a `mlflow` database on the same RDS | no second database |
| Access | `kubectl port-forward` (no load balancer) | free and private; `PUBLIC_UI=1` adds an NLB open to **your IP only** |

## Cost

About **$0.27/hour** (~$6.50/day): EKS $0.10 + node $0.13 + RDS $0.02 + IPs/ECR ~$0.02.
A build-record-delete session of a few hours costs **~$2-5**; leaving it up for a month, ~$195.
OpenAI usage is separate (~$0.0016 per question). Prices are approximate us-east-1 on-demand
rates; check the AWS Pricing Calculator.

## Run

Needs `aws` (signed in), `eksctl`, `kubectl`, `docker` and the repo's `.env` (OpenAI key, models).

```bash
make eks-up                     # or deploy/eks/demo/up.sh; asks before creating anything, ~40 minutes
                                # PUBLIC_UI=1 / BUDGET_EMAIL=you@example.com / AWS_REGION=... optional
kubectl -n automind port-forward svc/automind-ui 8501:80      # http://localhost:8501
kubectl -n automind port-forward svc/automind-api 8000:80     # API, keys in deploy/eks/.state/
kubectl -n automind port-forward svc/mlflow 5001:5000         # MLflow traces from EKS
```

Stop the minikube port-forwards first (same local ports). `up.sh` switches kubectl to the
`automind-demo` context; `kubectl config use-context minikube` switches back.

`up.sh` is safe to re-run: each step skips what already exists. Your `.env` goes into a Kubernetes
secret, minus anything pointing at `localhost` (a local gateway or MLflow the pods cannot reach).
The database password and the test keys stay in `deploy/eks/.state/` (git-ignored, deleted by teardown).

## Delete (do not skip)

```bash
make eks-down                   # or deploy/eks/demo/teardown.sh
make eks-check                  # audit only: is anything left?
```

Teardown removes, in order: Kubernetes load balancers (before the cluster, or they are orphaned),
RDS with its subnet and security groups, the cluster with its node group and VPC, the ECR
repositories, log groups and local state. It ends with an audit of everything that could still
bill (cluster, RDS and snapshots, load balancers, EBS volumes, Elastic IPs, NAT gateways,
CloudFormation stacks, ECR). Check AWS Billing the next day: the daily cost should be about $0.

## Recording tips

- Fresh questions take ~15-20 s (the reranker on CPU); repeat a question in a new conversation for
  an instant cache hit, or set `USE_RERANKER=false` in the ConfigMap for faster takes.
- `kubectl get nodes -o wide`, `kubectl -n automind get pods` and the RDS console make good B-roll.
  The console shows your account ID in the top-right corner: blur it, or crop.
