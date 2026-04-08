#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Использование: ./run_gigachat.sh <путь_к_csv>"
  echo "Пример: ./run_gigachat.sh data/survey_trust.csv"
  exit 1
fi

if [ -z "${GIGACHAT_API_KEY:-}" ]; then
  echo "Переменная GIGACHAT_API_KEY не задана"
  exit 1
fi

export LLM_BACKEND=gigachat

exec venv/bin/python -u main.py "$1"
