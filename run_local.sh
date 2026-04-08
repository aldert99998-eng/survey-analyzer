#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Использование: ./run_local.sh <путь_к_csv>"
  echo "Пример: ./run_local.sh data/survey_trust.csv"
  exit 1
fi

export LLM_BACKEND=ollama
export OLLAMA_MODEL="${OLLAMA_MODEL:-qwen2.5:14b}"

exec venv/bin/python -u main.py "$1"
