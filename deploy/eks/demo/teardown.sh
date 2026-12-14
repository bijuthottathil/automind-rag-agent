#!/usr/bin/env bash
# Delete EVERYTHING up.sh created, in the order AWS needs, then audit for anything still billing.
#
#   deploy/eks/demo/teardown.sh            # asks first
#   YES=1 deploy/eks/demo/teardown.sh      # no prompt
#   deploy/eks/demo/teardown.sh --check    # only the audit: is anything left?
#
# Order matters:
#   1. Kubernetes load balancers, while the cluster still exists (else the NLB/ALB is orphaned
#      and keeps billing)
#   2. RDS, its subnet group and security group (their network interfaces block VPC deletion)
#   3. the cluster, node group and VPC (eksctl's CloudFormation stacks)
#   4. ECR repositories, log groups, local state (DB password, test keys)
# It keeps going when a step fails and reports what is left at the end. Safe to re-run.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CLUSTER=automind-demo
REGION="${AWS_REGION:-us-east-1}"
DB_ID=automind-demo-db
STATE="$ROOT/deploy/eks/.state"

say() { printf '\n\033[1;34m== %s\033[0m\n' "$*"; }
ok()  { printf '  \033[32m✓\033[0m %s\n' "$*"; }
bad() { printf '  \033[31m✗ %s\033[0m\n' "$*"; LEFT=$((LEFT + 1)); }

aws sts get-caller-identity >/dev/null 2>&1 || { echo "AWS CLI is not signed in"; exit 1; }

audit() {
  say "Audit: anything from the demo still in $REGION?"
  LEFT=0
  if aws eks describe-cluster --region "$REGION" --name "$CLUSTER" >/dev/null 2>&1; then
    bad "EKS cluster $CLUSTER (\$0.10/h)"; else ok "no EKS cluster"; fi
  if aws rds describe-db-instances --region "$REGION" --db-instance-identifier "$DB_ID" >/dev/null 2>&1; then
    bad "RDS instance $DB_ID"; else ok "no RDS instance"; fi
  local n
  n="$(aws rds describe-db-snapshots --region "$REGION" --db-instance-identifier "$DB_ID" \
        --query 'length(DBSnapshots)' --output text 2>/dev/null || echo 0)"
  [ "${n:-0}" = 0 ] && ok "no RDS snapshots" || bad "$n RDS snapshot(s) of $DB_ID (storage billing)"
  n=0
  for arn in $(aws elbv2 describe-load-balancers --region "$REGION" --query 'LoadBalancers[].LoadBalancerArn' --output text 2>/dev/null); do
    aws elbv2 describe-tags --region "$REGION" --resource-arns "$arn" \
      --query "TagDescriptions[0].Tags[?Key=='kubernetes.io/cluster/$CLUSTER' || Key=='elbv2.k8s.aws/cluster']" \
      --output text 2>/dev/null | grep -q . && n=$((n + 1))
  done
  for name in $(aws elb describe-load-balancers --region "$REGION" --query 'LoadBalancerDescriptions[].LoadBalancerName' --output text 2>/dev/null); do
    aws elb describe-tags --region "$REGION" --load-balancer-names "$name" \
      --query "TagDescriptions[0].Tags[?Key=='kubernetes.io/cluster/$CLUSTER']" --output text 2>/dev/null | grep -q . && n=$((n + 1))
  done
  [ "$n" = 0 ] && ok "no load balancers from the cluster" || bad "$n load balancer(s) tagged for $CLUSTER"
  n="$(aws ec2 describe-volumes --region "$REGION" --filters Name=status,Values=available \
        "Name=tag-key,Values=kubernetes.io/cluster/$CLUSTER" --query 'length(Volumes)' --output text 2>/dev/null || echo 0)"
  [ "${n:-0}" = 0 ] && ok "no orphaned EBS volumes" || bad "$n unattached EBS volume(s) from the cluster"
  n="$(aws ec2 describe-addresses --region "$REGION" --query 'length(Addresses[?AssociationId==null])' --output text 2>/dev/null || echo 0)"
  [ "${n:-0}" = 0 ] && ok "no unattached Elastic IPs" || bad "$n unattached Elastic IP(s) in $REGION (check if they are the demo's)"
  n="$(aws ec2 describe-nat-gateways --region "$REGION" --filter Name=state,Values=available,pending \
        "Name=tag:alpha.eksctl.io/cluster-name,Values=$CLUSTER" --query 'length(NatGateways)' --output text 2>/dev/null || echo 0)"
  [ "${n:-0}" = 0 ] && ok "no NAT gateways" || bad "$n NAT gateway(s) from the cluster"
  local stacks
  stacks="$(aws cloudformation list-stacks --region "$REGION" \
             --query "StackSummaries[?starts_with(StackName,'eksctl-$CLUSTER') && StackStatus!='DELETE_COMPLETE'].StackName" \
             --output text 2>/dev/null)"
  [ -z "$stacks" ] && ok "no eksctl CloudFormation stacks" || bad "stacks left: $stacks"
  for repo in automind automind-mlflow; do
    if aws ecr describe-repositories --region "$REGION" --repository-names "$repo" >/dev/null 2>&1; then
      bad "ECR repository $repo (\$0.10/GB-month)"; else ok "no ECR repository $repo"; fi
  done
  echo
  if [ "$LEFT" = 0 ]; then
    printf '\033[1;32mNothing from the demo is left in %s. Check Billing tomorrow: the daily cost should be ~$0.\033[0m\n' "$REGION"
  else
    printf '\033[1;31m%s item(s) still exist. Re-run this script, or delete them in the AWS console.\033[0m\n' "$LEFT"
  fi
  return "$LEFT"
}

if [ "${1:-}" = --check ]; then audit; exit $?; fi

echo "This deletes the AutoMind demo in $REGION: cluster, node, database (all data), images."
if [ "${YES:-}" != 1 ]; then
  read -r -p "Delete everything? [y/N] " a; [ "$a" = y ] || [ "$a" = Y ] || exit 1
fi

# ---------------------------------------------------------------- 1. load balancers
say "1/5 Kubernetes load balancers"
if aws eks describe-cluster --region "$REGION" --name "$CLUSTER" >/dev/null 2>&1 &&
   aws eks update-kubeconfig --region "$REGION" --name "$CLUSTER" --alias "$CLUSTER" >/dev/null 2>&1; then
  K="kubectl --context $CLUSTER"
  $K delete ingress --all -A --ignore-not-found --wait=true 2>/dev/null
  for svc in $($K get svc -A -o jsonpath='{range .items[?(@.spec.type=="LoadBalancer")]}{.metadata.namespace}/{.metadata.name}{" "}{end}' 2>/dev/null); do
    $K -n "${svc%/*}" delete svc "${svc#*/}" --wait=true && echo "  deleted service $svc"
  done
  echo "  waiting for AWS to remove the load balancers..."
  for _ in $(seq 36); do
    left=0
    for name in $(aws elb describe-load-balancers --region "$REGION" --query 'LoadBalancerDescriptions[].LoadBalancerName' --output text 2>/dev/null); do
      aws elb describe-tags --region "$REGION" --load-balancer-names "$name" \
        --query "TagDescriptions[0].Tags[?Key=='kubernetes.io/cluster/$CLUSTER']" --output text 2>/dev/null | grep -q . && left=1
    done
    for arn in $(aws elbv2 describe-load-balancers --region "$REGION" --query 'LoadBalancers[].LoadBalancerArn' --output text 2>/dev/null); do
      aws elbv2 describe-tags --region "$REGION" --resource-arns "$arn" \
        --query "TagDescriptions[0].Tags[?Key=='kubernetes.io/cluster/$CLUSTER']" --output text 2>/dev/null | grep -q . && left=1
    done
    [ "$left" = 0 ] && break; sleep 5
  done
  ok "load balancers gone"
else
  ok "no cluster: nothing to do"
fi

# ---------------------------------------------------------------- 2. database
say "2/5 RDS database (5-10 minutes)"
if aws rds describe-db-instances --region "$REGION" --db-instance-identifier "$DB_ID" >/dev/null 2>&1; then
  aws rds delete-db-instance --region "$REGION" --db-instance-identifier "$DB_ID" \
    --skip-final-snapshot --delete-automated-backups >/dev/null 2>&1
  aws rds wait db-instance-deleted --region "$REGION" --db-instance-identifier "$DB_ID" && ok "database deleted"
else
  ok "no database"
fi
aws rds delete-db-subnet-group --region "$REGION" --db-subnet-group-name "$DB_ID" >/dev/null 2>&1 && ok "subnet group deleted"
for sg in $(aws ec2 describe-security-groups --region "$REGION" --filters "Name=group-name,Values=$DB_ID" \
             --query 'SecurityGroups[].GroupId' --output text 2>/dev/null); do
  for _ in $(seq 12); do   # the deleted instance's network interface takes a minute to detach
    aws ec2 delete-security-group --region "$REGION" --group-id "$sg" >/dev/null 2>&1 && { ok "security group $sg deleted"; break; }
    sleep 10
  done
done

# ---------------------------------------------------------------- 3. cluster
say "3/5 EKS cluster, node group and VPC (10-15 minutes)"
if aws eks describe-cluster --region "$REGION" --name "$CLUSTER" >/dev/null 2>&1; then
  eksctl delete cluster --region "$REGION" --name "$CLUSTER" --wait && ok "cluster deleted"
else
  ok "no cluster"
fi
kubectl config delete-context "$CLUSTER" >/dev/null 2>&1 || true

# ---------------------------------------------------------------- 4. images and logs
say "4/5 ECR repositories and log groups"
for repo in automind automind-mlflow; do
  aws ecr delete-repository --region "$REGION" --repository-name "$repo" --force >/dev/null 2>&1 && ok "ECR $repo deleted"
done
for lg in $(aws logs describe-log-groups --region "$REGION" --log-group-name-prefix "/aws/eks/$CLUSTER" \
             --query 'logGroups[].logGroupName' --output text 2>/dev/null); do
  aws logs delete-log-group --region "$REGION" --log-group-name "$lg" && ok "log group $lg deleted"
done

# ---------------------------------------------------------------- 5. local state
say "5/5 Local state"
rm -rf "$STATE" && ok "removed $STATE (database password, test keys)"
echo "  (an 'automind-demo' AWS Budget, if you made one, is free and stays; delete it in Billing if you like)"

audit
