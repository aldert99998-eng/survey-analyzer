#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Использование: ./run_nemotron.sh <путь_к_csv>"
  echo "Пример: ./run_nemotron.sh data/survey_trust.csv"
  exit 1
fi

export LLM_BACKEND=llama_cpp
export LLAMA_CPP_URL="${LLAMA_CPP_URL:-http://127.0.0.1:8000}"
export LLAMA_CPP_MODEL="${LLAMA_CPP_MODEL:-nemotron-nano-12b}"

exec venv/bin/python -u main.py "$1"
