#!/usr/bin/env bash
set -euo pipefail

# Export your Runcrate API key first:
#   export RUNCRATE_API_KEY="rc_live_..."

MODEL_URI="${MODEL_URI:-s3://my-bucket/mlflow/iris-classifier}"
DEPLOYMENT_NAME="${DEPLOYMENT_NAME:-iris-classifier}"

mlflow deployments help -t runcrate

mlflow deployments create \
  -t runcrate \
  --name "$DEPLOYMENT_NAME" \
  -m "$MODEL_URI" \
  -C gpu_type=L40S \
  -C gpu_count=1 \
  -C extra_pip_packages=boto3,scikit-learn \
  -C idle_shutdown_minutes=30

mlflow deployments list -t runcrate
mlflow deployments get -t runcrate --name "$DEPLOYMENT_NAME"
mlflow deployments delete -t runcrate --name "$DEPLOYMENT_NAME"
