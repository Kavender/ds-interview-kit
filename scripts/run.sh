#!/usr/bin/env bash
set -euo pipefail

# Load env vars if .env exists
[ -f .env ] && set -a && source .env && set +a

echo "Running clarasight interview solution..."
python -m src.clarasight.main "$@"
