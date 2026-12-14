#!/usr/bin/env bash
# Deploy (or update) Prometheus + Grafana in minikube from the shared configs in deploy/monitoring/.
#   deploy/minikube/monitoring/apply.sh
#   kubectl -n monitoring port-forward svc/grafana 3001:3000      # http://localhost:3001
#   kubectl -n monitoring port-forward svc/prometheus 9090:9090   # http://localhost:9090
set -euo pipefail
cd "$(dirname "$0")/../../.."
K="kubectl --context ${KUBE_CONTEXT:-minikube}"
cm() { $K -n monitoring create configmap "$@" --dry-run=client -o yaml | $K apply -f - >/dev/null; }

$K apply -f deploy/minikube/monitoring/monitoring.yaml >/dev/null      # namespace first
cm prometheus-config --from-file=prometheus.yml=deploy/minikube/monitoring/prometheus.yml \
                     --from-file=alerts.yml=deploy/monitoring/alerts.yml
cm grafana-datasources --from-file=deploy/monitoring/grafana/provisioning/datasources/prometheus.yml
cm grafana-dashboard-providers --from-file=deploy/monitoring/grafana/provisioning/dashboards/automind.yml
cm grafana-dashboards --from-file=deploy/monitoring/grafana/dashboards/automind.json
# Pick up changed ConfigMaps
$K -n monitoring rollout restart deploy/prometheus deploy/grafana >/dev/null
$K -n monitoring rollout status deploy/prometheus --timeout=3m
$K -n monitoring rollout status deploy/grafana --timeout=3m
echo "Grafana:    kubectl -n monitoring port-forward svc/grafana 3001:3000     -> http://localhost:3001"
echo "Prometheus: kubectl -n monitoring port-forward svc/prometheus 9090:9090  -> http://localhost:9090"
