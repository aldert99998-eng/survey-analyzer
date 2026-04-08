"""
ReAct-агент для анализа социологических данных.

Цикл: думает → выбирает инструмент → получает результат → думает → ...
Агент сам решает порядок анализа, какие гипотезы проверять, на что обратить внимание.
"""

from __future__ import annotations

import json
import re
from agent.core import ask_llm
from agent.tools_registry import get_tools_description, execute_tool, TOOL_MAP


MAX_STEPS = 20
MAX_CONSECUTIVE_ERRORS = 3

# Порядок инструментов по умолчанию — fallback если LLM не справляется
DEFAULT_PIPELINE = [
    ("load_data", {}),
    ("describe_structure", {}),
    ("compute_distributions", {}),
    ("compute_correlations", {}),
    ("analyze_demographics", {}),
    ("cluster_respondents", {}),
    ("mine_candidates", {}),
    ("formulate_hypotheses", {}),
    ("test_hypothesis", {"id": "all"}),
    ("apply_fdr", {}),
    ("write_summary", {}),
    ("generate_report", {}),
]


def _build_system_prompt() -> str:
    tools_desc = get_tools_description()
    return f"""Ты — AI-агент, аналитик социологических данных. Твоя задача — самостоятельно провести полный анализ датасета об уровне доверия населения к социальным институтам.

У тебя есть инструменты. На каждом шаге ты решаешь, какой инструмент вызвать следующим.

ДОСТУПНЫЕ ИНСТРУМЕНТЫ:
{tools_desc}

ПРАВИЛА:
1. На каждом шаге ответь СТРОГО в формате JSON:
   {{"thought": "твои рассуждения — что уже сделано, что нужно дальше", "tool": "имя_инструмента", "params": {{}}}}
2. Когда анализ завершён и отчёт сгенерирован, ответь:
   {{"thought": "анализ завершён", "tool": "finish", "params": {{}}}}
3. Ты ДОЛЖЕН вызвать load_data первым.
4. Перед формулировкой гипотез проведи разведочный анализ — но ты сам решаешь, какие инструменты EDA использовать и в каком порядке.
5. Ты можешь пропустить инструмент, если считаешь его ненужным для конкретного датасета.
6. Верни ТОЛЬКО JSON, без пояснений вне JSON."""


def _build_step_prompt(history: list, state: dict) -> str:
    """Формирует промпт для очередного шага."""
    state_summary_parts = []
    if state.get("df") is not None:
        state_summary_parts.append(f"Данные загружены: {state['df'].shape[0]} строк × {state['df'].shape[1]} столбцов")
    if state.get("distributions"):
        state_summary_parts.append(f"Распределения: рассчитаны ({len(state['distributions'])} институтов)")
    if state.get("correlations"):
        state_summary_parts.append("Корреляции: рассчитаны")
    if state.get("demographics"):
        state_summary_parts.append("Демографический анализ: выполнен")
    if state.get("clusters"):
        state_summary_parts.append(f"Кластеризация: {state['clusters'].get('optimal_k', '?')} кластеров")
    if state.get("candidates"):
        state_summary_parts.append(f"Кандидаты: {len(state['candidates'])} паттернов")
    if state.get("hypotheses"):
        state_summary_parts.append(f"Гипотезы: {len(state['hypotheses'])} сформулировано")
    if state.get("hypotheses_results"):
        tested = len(state["hypotheses_results"])
        confirmed = sum(1 for h in state["hypotheses_results"] if h.get("significant"))
        state_summary_parts.append(f"Тесты: {tested} выполнено, {confirmed} подтверждено")
    if state.get("summary"):
        state_summary_parts.append("Резюме: написано")
    if state.get("report_path"):
        state_summary_parts.append(f"Отчёт: {state['report_path']}")

    state_text = "\n".join(state_summary_parts) if state_summary_parts else "Пусто — анализ ещё не начат."

    history_text = ""
    # Показываем последние 6 шагов чтобы не переполнить контекст
    recent = history[-6:]
    for step in recent:
        history_text += f"\n--- Шаг {step['step']} ---\n"
        history_text += f"Мысль: {step.get('thought', '')}\n"
        history_text += f"Инструмент: {step['tool']}\n"
        result_preview = step.get("result", "")
        if len(result_preview) > 600:
            result_preview = result_preview[:600] + "..."
        history_text += f"Результат: {result_preview}\n"

    prompt = f"""ТЕКУЩЕЕ СОСТОЯНИЕ АНАЛИЗА:
{state_text}

ИСТОРИЯ ДЕЙСТВИЙ:{history_text}

Какой инструмент вызвать следующим? Ответь JSON: {{"thought": "...", "tool": "...", "params": {{}}}}"""

    return prompt


def _parse_agent_response(raw: str) -> dict | None:
    """Извлекает JSON из ответа агента."""
    text = raw.strip()

    # Убираем markdown-обёртку
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:])
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]

    # Пробуем напрямую
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Ищем JSON-объект в тексте
    match = re.search(r'\{[^{}]*"tool"\s*:\s*"[^"]+?"[^{}]*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Более жадный поиск
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass

    return None


def run_react_agent(llm, csv_path: str, verbose: bool = True) -> dict:
    """
    Запускает ReAct-цикл.

    Возвращает state со всеми результатами анализа.
    """
    state = {"llm": llm, "csv_path": csv_path}
    history = []
    system_prompt = _build_system_prompt()
    consecutive_errors = 0
    fallback_index = 0

    if verbose:
        print("=" * 60)
        print("  SURVEY AUTO-ANALYZER (ReAct Agent)")
        print("=" * 60)

    for step_num in range(1, MAX_STEPS + 1):
        if verbose:
            print(f"\n{'─' * 40} Шаг {step_num} {'─' * 40}")

        # Спрашиваем агента
        step_prompt = _build_step_prompt(history, state)
        full_prompt = system_prompt + "\n\n" + step_prompt
        raw_response = ask_llm(llm, full_prompt)

        if verbose:
            # Показываем укороченный ответ LLM
            preview = raw_response[:200] + "..." if len(raw_response) > 200 else raw_response
            print(f"  LLM: {preview}")

        parsed = _parse_agent_response(raw_response)

        # Если не удалось распарсить — fallback
        if not parsed or "tool" not in parsed:
            consecutive_errors += 1
            if verbose:
                print(f"  [!] Не удалось распарсить ответ (ошибка {consecutive_errors}/{MAX_CONSECUTIVE_ERRORS})")

            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                if verbose:
                    print("  [FALLBACK] Переключаюсь на стандартный pipeline")
                # Используем fallback pipeline
                parsed = _get_fallback_step(state, fallback_index)
                if parsed is None:
                    break
                fallback_index += 1
                consecutive_errors = 0
            else:
                history.append({
                    "step": step_num,
                    "thought": "Ошибка парсинга",
                    "tool": "error",
                    "result": "Не удалось распарсить JSON. Ответь строго в формате JSON.",
                })
                continue

        consecutive_errors = 0  # Сброс при успешном парсинге
        tool_name = parsed.get("tool", "")
        thought = parsed.get("thought", "")
        params = parsed.get("params", {})

        if verbose:
            print(f"  Мысль: {thought}")
            print(f"  Инструмент: {tool_name}")

        # Финиш
        if tool_name == "finish":
            if verbose:
                print("\n  Агент завершил анализ.")
            history.append({"step": step_num, "thought": thought, "tool": "finish", "result": "Анализ завершён."})
            # Дозавершаем обязательные шаги (summary + report)
            _ensure_completion(state, verbose)
            break

        # Выполняем инструмент
        result = execute_tool(tool_name, state, params or {})

        if verbose:
            result_preview = result[:300] + "..." if len(result) > 300 else result
            print(f"  Результат: {result_preview}")

        history.append({
            "step": step_num,
            "thought": thought,
            "tool": tool_name,
            "params": params,
            "result": result,
        })
    else:
        if verbose:
            print(f"\n  [!] Достигнут лимит шагов ({MAX_STEPS}). Завершаю принудительно.")
        # Дозавершаем обязательные шаги
        _ensure_completion(state, verbose)

    state["history"] = history
    return state


def _get_fallback_step(state: dict, index: int) -> dict | None:
    """Возвращает следующий шаг из fallback pipeline, пропуская уже выполненные."""
    # Определяем, какие шаги уже сделаны по состоянию
    done_checks = {
        "load_data": state.get("df") is not None,
        "describe_structure": state.get("data_summary") is not None,
        "compute_distributions": state.get("distributions") is not None,
        "compute_correlations": state.get("correlations") is not None,
        "analyze_demographics": state.get("demographics") is not None,
        "cluster_respondents": state.get("clusters") is not None,
        "mine_candidates": state.get("candidates") is not None,
        "formulate_hypotheses": state.get("hypotheses") is not None,
        "test_hypothesis": bool(state.get("hypotheses_results")),
        "apply_fdr": False,  # Всегда можно запускать
        "write_summary": state.get("summary") is not None,
        "generate_report": state.get("report_path") is not None,
    }

    remaining = [(name, params) for name, params in DEFAULT_PIPELINE if not done_checks.get(name, False)]

    if index < len(remaining):
        name, params = remaining[0]  # Берём первый невыполненный
        return {"thought": f"[fallback] Выполняю {name}", "tool": name, "params": params}
    return None


def _ensure_completion(state: dict, verbose: bool = True):
    """Дозавершает обязательные шаги если агент не успел."""
    required_steps = [
        ("write_summary", {}, "summary"),
        ("generate_report", {}, "report_path"),
    ]
    for tool_name, params, state_key in required_steps:
        if state.get(state_key) is None:
            # Проверяем зависимости
            tool = TOOL_MAP.get(tool_name)
            missing_deps = [k for k in tool["required_state"] if state.get(k) is None]
            if missing_deps:
                if verbose:
                    print(f"  [!] Пропускаю {tool_name}: не хватает {', '.join(missing_deps)}")
                continue
            if verbose:
                print(f"  [AUTO] Выполняю {tool_name}...")
            result = execute_tool(tool_name, state, params)
            if verbose:
                print(f"  {result[:200]}")
