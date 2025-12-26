#!/usr/bin/env bash
set -euo pipefail

REMOTE_HOST="${REMOTE_HOST:-carlos@dns3.aviait.com.br}"
REMOTE_PATH="${REMOTE_PATH:-~/dev/coin-neural-network}"

rsync -avz --progress \
  --exclude ".venv" \
  --exclude "__pycache__" \
  --exclude ".git" \
  ./ "${REMOTE_HOST}:${REMOTE_PATH}"
