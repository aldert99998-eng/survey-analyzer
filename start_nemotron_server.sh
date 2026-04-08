#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${NEMOTRON_MODEL_PATH:-/home/albert/models/nvidia_NVIDIA-Nemotron-Nano-12B-v2-Q8_0.gguf}"
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-/home/albert/llama.cpp/build/bin/llama-server}"
PORT="${LLAMA_CPP_PORT:-8000}"
HOST="${LLAMA_CPP_HOST:-127.0.0.1}"

exec "${LLAMA_SERVER_BIN}" \
  -m "${MODEL_PATH}" \
  --host "${HOST}" \
  --port "${PORT}" \
  -ngl 99 \
  -c 8192 \
  --reasoning-format none \
  --chat-template chatml
