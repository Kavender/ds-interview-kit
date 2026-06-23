#!/usr/bin/env bash
set -euo pipefail

# Load env vars if .env exists
[ -f .env ] && set -a && source .env && set +a

# Handle subcommands
case "${1:-}" in
  eda-app)
    echo "Launching EDA Streamlit app..."
    PYTHONPATH=src .venv/bin/streamlit run recipes/streamlit_eda.py
    ;;
  *)
    echo "Running clarasight interview solution..."
    python -m src.clarasight.main "$@"
    ;;
esac
