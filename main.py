#!/usr/bin/env python3
"""
Survey Auto-Analyzer: AI-агент для анализа социологических данных.

Агент самостоятельно решает, какие инструменты вызвать, в каком порядке
провести анализ, какие гипотезы сформулировать и проверить.

Запуск:
    python main.py data/survey_trust.csv
    python main.py data/survey_trust.csv --fallback   # без LLM, фиксированный pipeline

Агент автоматически:
1. Загружает и очищает данные
2. Сам решает порядок разведочного анализа
3. Находит статистические паттерны
4. Генерирует и проверяет гипотезы
5. Формирует читаемый HTML/PDF-отчёт
"""

import sys
import os
import json

# Добавляем корень проекта в path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from config import OUTPUT_DIR, CLUSTER_RANGE, MAX_HYPOTHESES, LLM_BACKEND
from agent.core import create_llm
from agent.react_agent import run_react_agent, DEFAULT_PIPELINE
from agent.tools_registry import execute_tool


def run_agent_pipeline(csv_path: str):
    """Запускает агентный pipeline — LLM сам управляет анализом."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("📡 Подключение к LLM...")
    llm = create_llm()

    state = run_react_agent(llm, csv_path, verbose=True)

    report_path = state.get("report_path")
    if report_path:
        print(f"\n{'=' * 60}")
        print(f"  ГОТОВО! Отчёт: {report_path}")
        if state.get("pdf_path"):
            print(f"  PDF: {state['pdf_path']}")
        print(f"{'=' * 60}")
    else:
        print("\n[!] Отчёт не был сгенерирован. Проверьте логи выше.")

    # Сохраняем историю решений агента
    history = state.get("history", [])
    history_path = os.path.join(OUTPUT_DIR, "agent_history.json")
    serializable_history = []
    for step in history:
        serializable_history.append({
            "step": step.get("step"),
            "thought": step.get("thought", ""),
            "tool": step.get("tool", ""),
            "params": step.get("params", {}),
            "result": step.get("result", "")[:500],  # Обрезаем длинные результаты
        })
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(serializable_history, f, ensure_ascii=False, indent=2)
    print(f"  История агента: {history_path}")

    return report_path


def run_fallback_pipeline(csv_path: str):
    """Фиксированный pipeline без агентного цикла (для отладки или без LLM)."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  SURVEY AUTO-ANALYZER (Fallback Pipeline)")
    print("=" * 60)

    print("\n📡 Подключение к LLM...")
    llm = create_llm()

    state = {"llm": llm, "csv_path": csv_path}

    for i, (tool_name, params) in enumerate(DEFAULT_PIPELINE, 1):
        print(f"\n  Шаг {i}: {tool_name}...")
        result = execute_tool(tool_name, state, params)
        preview = result[:300] + "..." if len(result) > 300 else result
        print(f"  {preview}")

    report_path = state.get("report_path")
    if report_path:
        print(f"\n{'=' * 60}")
        print(f"  ГОТОВО! Отчёт: {report_path}")
        print(f"{'=' * 60}")

    return report_path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование: python main.py <путь_к_csv>")
        print("               python main.py <путь_к_csv> --fallback")
        print("Пример: python main.py data/survey_trust.csv")
        sys.exit(1)

    csv_path = sys.argv[1]
    if not os.path.exists(csv_path):
        print(f"Файл не найден: {csv_path}")
        sys.exit(1)

    use_fallback = "--fallback" in sys.argv

    if use_fallback:
        run_fallback_pipeline(csv_path)
    else:
        run_agent_pipeline(csv_path)
