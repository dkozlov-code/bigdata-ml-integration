#!/bin/sh
set -eu
exec mlflow server --host 0.0.0.0 --port 5000 --workers 2 \
  --backend-store-uri sqlite:////tracking/mlflow.db \
  --artifacts-destination /tracking/artifacts \
  --allowed-hosts "mlflow,mlflow:5000,localhost:${MLFLOW_PORT:-5000},127.0.0.1:${MLFLOW_PORT:-5000}"
