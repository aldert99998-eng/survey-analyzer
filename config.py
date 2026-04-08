"""
Конфигурация проекта.

Все переменные загружаются из .env файла (или переменных окружения).

LLM_BACKEND:
  - "llama_cpp" -> локальная GGUF-модель через llama-server (рекомендуется)
  - "gigachat"  -> API Сбера (нужен ключ с developers.sber.ru/studio)
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# ВЫБОР LLM
# ============================================================
LLM_BACKEND = os.getenv("LLM_BACKEND", "llama_cpp").strip().lower()

# --- llama.cpp server (локальная GGUF-модель) ---
LLAMA_CPP_URL = os.getenv("LLAMA_CPP_URL", "http://127.0.0.1:8000")
LLAMA_CPP_MODEL = os.getenv("LLAMA_CPP_MODEL", "nemotron-nano-12b")

# --- GigaChat (Сбер API) ---
GIGACHAT_CREDENTIALS = os.getenv("GIGACHAT_CREDENTIALS") or os.getenv("GIGACHAT_API_KEY", "YOUR_API_KEY_HERE")
GIGACHAT_SCOPE = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
GIGACHAT_MODEL = os.getenv("GIGACHAT_MODEL", "GigaChat")

# --- Общие настройки LLM ---
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2000"))

# --- Pipeline Settings ---
MAX_HYPOTHESES = int(os.getenv("MAX_HYPOTHESES", "6"))
CLUSTER_RANGE = (2, 6)
PCA_COMPONENTS = 2
SIGNIFICANCE_LEVEL = float(os.getenv("SIGNIFICANCE_LEVEL", "0.05"))

# --- Paths ---
DATA_DIR = "data"
OUTPUT_DIR = "output"
