"""
Реестр инструментов для ReAct-агента.

Каждый инструмент:
- name: уникальное имя для вызова
- description: текстовое описание для LLM
- function: callable(state, params) -> str (результат для LLM)
- required_state: какие ключи state должны быть заполнены до вызова
"""

import json
import os
import pandas as pd
import numpy as np

from config import OUTPUT_DIR, CLUSTER_RANGE, MAX_HYPOTHESES
from tools.preprocessing import load_and_describe, clean_data, get_column_summary
from tools.eda import (
    compute_trust_distributions,
    compute_correlations,
    compute_demographics_vs_trust,
    perform_clustering,
)
from tools.candidate_mining import (
    mine_hypothesis_candidates,
    format_candidates_for_llm,
    build_candidate_fallback_hypotheses,
)
from tools.hypothesis import run_test, apply_fdr_correction, normalize_test_spec


# ---------------------------------------------------------------------------
# Tool implementations — каждая принимает (state, params) и возвращает строку
# ---------------------------------------------------------------------------

def _build_structure_analysis_fallback(state: dict, data_summary: str) -> str:
    """Детерминированный fallback для раздела анализа структуры."""
    df = state.get("df")
    description = state.get("description", {})
    clean_log = state.get("clean_log", {})
    columns_info = clean_log.get("columns_info", {})

    trust_cols = [c for c in (df.columns if df is not None else []) if c.startswith("trust_") and "_encoded" not in c]
    encoded_cols = [c for c in (df.columns if df is not None else []) if c.endswith("_encoded")]
    numeric_cols = columns_info.get("numeric", [])
    categorical_cols = columns_info.get("categorical", [])
    id_cols = columns_info.get("id", [])

    missing_percent = description.get("missing_percent", {})
    top_missing = sorted(
        [(col, pct) for col, pct in missing_percent.items() if pct],
        key=lambda item: item[1],
        reverse=True,
    )[:5]

    actions = clean_log.get("actions", [])
    actions_preview = actions[:5]

    lines = [
        "### Что найдено в структуре данных",
        f"- Обнаружено {len(trust_cols)} переменных доверия, {len(numeric_cols)} числовых столбцов и {len(categorical_cols)} категориальных.",
    ]

    if id_cols:
        lines.append(f"- Похожие на идентификаторы столбцы исключены из интерпретации: {', '.join(id_cols[:5])}.")
    if encoded_cols:
        lines.append(f"- Для дальнейшего анализа подготовлено {len(encoded_cols)} числовых кодировок категорий.")

    lines.extend([
        "",
        "### Потенциальные проблемы качества данных",
    ])

    if top_missing:
        missing_text = ", ".join(f"{col}: {pct}%" for col, pct in top_missing)
        lines.append(f"- Наибольшая доля пропусков: {missing_text}.")
    else:
        lines.append("- Существенных пропусков по исходным столбцам не обнаружено.")

    if actions_preview:
        lines.append("- Во время очистки были применены автоматические исправления:")
        lines.extend(f"  - {action}" for action in actions_preview)
        if len(actions) > len(actions_preview):
            lines.append(f"  - ... и ещё {len(actions) - len(actions_preview)} действий очистки.")
    else:
        lines.append("- Явных проблем, потребовавших автоматической очистки, почти не выявлено.")

    lines.extend([
        "",
        "### Что стоит анализировать дальше",
        "- Проверить распределения всех переменных доверия и выделить институты с максимальным разбросом оценок.",
        "- Оценить корреляции между институтами, чтобы найти устойчивые блоки доверия и недоверия.",
        "- Сопоставить доверие с возрастом, образованием, полом и типом региона, так как эти переменные обычно дают содержательные различия.",
        "- Использовать кластеризацию, чтобы проверить, есть ли сегменты респондентов с общим профилем доверия.",
    ])

    return "\n".join(lines)

def _tool_load_data(state: dict, params: dict) -> str:
    csv_path = params.get("csv_path") or state.get("csv_path")
    if not csv_path:
        return "Ошибка: не указан csv_path"
    if not os.path.exists(csv_path):
        return f"Ошибка: файл не найден: {csv_path}"

    df_raw, description = load_and_describe(csv_path)
    df, clean_log = clean_data(df_raw)

    state["df_raw"] = df_raw
    state["df"] = df
    state["description"] = description
    state["clean_log"] = clean_log

    actions_preview = clean_log["actions"][:5]
    extra = len(clean_log["actions"]) - 5
    summary = (
        f"Загружено: {description['rows']} строк × {description['columns']} столбцов.\n"
        f"Очистка: {len(clean_log['actions'])} действий.\n"
    )
    for a in actions_preview:
        summary += f"  - {a}\n"
    if extra > 0:
        summary += f"  ... и ещё {extra} действий\n"
    return summary


def _tool_describe_structure(state: dict, params: dict) -> str:
    df = state.get("df")
    if df is None:
        return "Ошибка: данные не загружены. Сначала вызови load_data."

    llm = state.get("llm")
    data_summary = get_column_summary(df)
    structure_analysis = _build_structure_analysis_fallback(state, data_summary)

    if llm is not None:
        from agent.core import agent_analyze_structure

        llm_analysis = agent_analyze_structure(llm, data_summary).strip()
        if llm_analysis and not llm_analysis.lower().startswith("ошибка"):
            structure_analysis = llm_analysis

    state["data_summary"] = data_summary
    state["structure_analysis"] = structure_analysis

    preview_lines = [line for line in structure_analysis.splitlines() if line.strip()][:4]
    preview = "\n".join(preview_lines)
    return f"{data_summary}\n\nАнализ структуры:\n{preview}"


def _tool_compute_distributions(state: dict, params: dict) -> str:
    df = state.get("df")
    if df is None:
        return "Ошибка: данные не загружены."
    distributions = compute_trust_distributions(df, OUTPUT_DIR)
    state["distributions"] = distributions

    lines = ["Средние значения доверия:"]
    for inst, info in sorted(distributions.items(), key=lambda x: x[1]["mean"], reverse=True):
        lines.append(f"  {inst}: M={info['mean']}, SD={info['std']}")
    return "\n".join(lines)


def _tool_compute_correlations(state: dict, params: dict) -> str:
    df = state.get("df")
    if df is None:
        return "Ошибка: данные не загружены."
    correlations = compute_correlations(df, OUTPUT_DIR)
    state["correlations"] = correlations

    lines = ["Топ-5 сильнейших корреляций:"]
    for p in correlations["top_positive"][:5]:
        lines.append(f"  {p['var1']} ↔ {p['var2']}: r={p['correlation']}")
    neg = correlations.get("top_negative", [])
    if neg:
        lines.append("Отрицательные корреляции:")
        for p in neg[:3]:
            lines.append(f"  {p['var1']} ↔ {p['var2']}: r={p['correlation']}")
    return "\n".join(lines)


def _tool_analyze_demographics(state: dict, params: dict) -> str:
    df = state.get("df")
    if df is None:
        return "Ошибка: данные не загружены."
    demographics = compute_demographics_vs_trust(df, OUTPUT_DIR)
    state["demographics"] = demographics

    lines = ["Демографический анализ завершён."]
    if "trust_by_age" in demographics:
        lines.append(f"  Возрастных групп: {len(next(iter(demographics['trust_by_age'].values()), {}))}")
    if "trust_by_gender" in demographics:
        lines.append("  Гендерный разрез: рассчитан")
    if "trust_by_education" in demographics:
        lines.append("  Образовательный разрез: рассчитан")

    # Показать самые большие различия по возрасту
    if "trust_by_age" in demographics:
        max_spread = 0
        max_inst = ""
        for inst, age_data in demographics["trust_by_age"].items():
            vals = [v for v in age_data.values() if v is not None]
            if len(vals) >= 2:
                spread = max(vals) - min(vals)
                if spread > max_spread:
                    max_spread = spread
                    max_inst = inst
        if max_inst:
            lines.append(f"  Наибольшее различие по возрасту: {max_inst} (разброс {max_spread:.2f})")
    return "\n".join(lines)


def _tool_cluster_respondents(state: dict, params: dict) -> str:
    df = state.get("df")
    if df is None:
        return "Ошибка: данные не загружены."
    clusters = perform_clustering(df, OUTPUT_DIR, n_clusters_range=CLUSTER_RANGE)
    state["clusters"] = clusters

    lines = [f"Оптимальное число кластеров: {clusters['optimal_k']}"]
    lines.append(f"Silhouette scores: {clusters['silhouette_scores']}")
    for cl_name, profile in clusters["profiles"].items():
        top = sorted(profile["mean_trust"].items(), key=lambda x: x[1], reverse=True)[:3]
        low = sorted(profile["mean_trust"].items(), key=lambda x: x[1])[:3]
        demo = profile.get("demographics", {})
        lines.append(
            f"  {cl_name}: {profile['size']} чел. ({profile['percent']}%), "
            f"высокое доверие: {', '.join(f'{k}={v}' for k, v in top)}, "
            f"низкое: {', '.join(f'{k}={v}' for k, v in low)}, "
            f"демографика: {demo}"
        )
    return "\n".join(lines)


def _tool_mine_candidates(state: dict, params: dict) -> str:
    df = state.get("df")
    if df is None:
        return "Ошибка: данные не загружены."
    candidates = mine_hypothesis_candidates(df)
    state["candidates"] = candidates

    text = format_candidates_for_llm(candidates)
    text += f"\nВсего найдено {len(candidates)} статистических паттернов."
    return text


def _tool_formulate_hypotheses(state: dict, params: dict) -> str:
    """Генерация гипотез через LLM + нормализация."""
    from agent.core import (
        agent_generate_hypotheses,
        parse_hypotheses_json,
        get_fallback_hypotheses,
    )

    df = state.get("df")
    llm = state.get("llm")
    distributions = state.get("distributions", {})
    candidates = state.get("candidates", [])
    clusters = state.get("clusters", {})

    if df is None or llm is None:
        return "Ошибка: данные или LLM не инициализированы."

    candidates_text = format_candidates_for_llm(candidates) if candidates else "Скрининг не выполнен."
    trust_cols = [c for c in df.columns if c.startswith("trust_") and "_encoded" not in c]

    eda_context = f"""
Средние значения доверия:
{json.dumps({k: v['mean'] for k, v in distributions.items()}, ensure_ascii=False, indent=2) if distributions else 'Не рассчитаны.'}

СТАТИСТИЧЕСКИЙ СКРИНИНГ (найденные паттерны, подкреплённые данными):
{candidates_text}

Доступные демографические переменные: age_group, gender, education, income, region_type, employment
Доступные столбцы доверия: {', '.join(trust_cols[:15])}
"""

    cluster_context = "{}"
    if clusters and "profiles" in clusters:
        cluster_context = json.dumps(
            {k: {"size": v["size"], "percent": v["percent"],
                 "top_trust": dict(sorted(v["mean_trust"].items(), key=lambda x: x[1], reverse=True)[:3]),
                 "low_trust": dict(sorted(v["mean_trust"].items(), key=lambda x: x[1])[:3]),
                 "demographics": v["demographics"]}
             for k, v in clusters["profiles"].items()},
            ensure_ascii=False, indent=2,
        )

    raw = agent_generate_hypotheses(llm, eda_context, cluster_context)
    hypotheses = parse_hypotheses_json(raw)

    candidate_fallbacks = build_candidate_fallback_hypotheses(candidates, max_hypotheses=MAX_HYPOTHESES) if candidates else []

    from main_helpers import normalize_generated_hypotheses
    hypotheses, dropped = normalize_generated_hypotheses(df, hypotheses, candidate_fallbacks)
    state["hypotheses"] = hypotheses

    lines = [f"Сгенерировано {len(hypotheses)} гипотез (отброшено LLM: {dropped}):"]
    for h in hypotheses:
        lines.append(f"  {h['id']}. [{h['test_type']}] {h['hypothesis']}")
    return "\n".join(lines)


def _tool_test_hypothesis(state: dict, params: dict) -> str:
    """Проверяет одну гипотезу по id или все сразу (id=all)."""
    from agent.core import agent_interpret_results

    df = state.get("df")
    llm = state.get("llm")
    hypotheses = state.get("hypotheses", [])

    if df is None or not hypotheses:
        return "Ошибка: данные или гипотезы не готовы."

    target_id = params.get("id", "all")

    if state.get("hypotheses_results") is None:
        state["hypotheses_results"] = []

    tested_ids = {r["id"] for r in state["hypotheses_results"]}

    to_test = hypotheses if target_id == "all" else [h for h in hypotheses if h["id"] == target_id]
    if not to_test:
        return f"Гипотеза с id={target_id} не найдена."

    lines = []
    for h in to_test:
        if h["id"] in tested_ids:
            lines.append(f"  Гипотеза {h['id']} уже протестирована — пропускаю.")
            continue

        test_spec = {"test_type": h.get("test_type"), "params": h.get("params", {})}
        result = run_test(df, test_spec)

        if "error" in result:
            interpretation = f"Тест не удалось выполнить: {result['error']}"
            significant = False
            p_val = "Н/Д"
            effect = "Н/Д"
            test_name = test_spec["test_type"]
        else:
            significant = bool(result.get("significant", False))
            p_val = result.get("p_value", "Н/Д")
            effect = (
                result.get("effect_size")
                or result.get("cohens_d")
                or result.get("cramers_v")
                or result.get("rho")
                or result.get("rank_biserial_r")
                or result.get("eta_squared")
                or result.get("interpretation")
                or "Н/Д"
            )
            if isinstance(effect, (int, float)):
                label = result.get("effect_size") or result.get("interpretation", "")
                if label and label != effect:
                    effect = f"{effect} ({label})"
            test_name = result.get("test", test_spec["test_type"])

            interpretation = agent_interpret_results(
                llm, h["hypothesis"],
                json.dumps(result, ensure_ascii=False, indent=2, default=str),
            )

        status = "Подтверждена" if significant else "Не подтверждена"
        lines.append(f"  Гипотеза {h['id']}: {status} (p={p_val}, effect={effect})")

        state["hypotheses_results"].append({
            "id": h["id"],
            "hypothesis": h["hypothesis"],
            "significant": bool(significant),
            "test_name": test_name,
            "p_value": p_val,
            "effect_size": str(effect),
            "interpretation": interpretation,
            "raw_result": result,
        })

    return "\n".join(lines) if lines else "Все гипотезы уже протестированы."


def _tool_apply_fdr(state: dict, params: dict) -> str:
    results = state.get("hypotheses_results", [])
    if len(results) < 2:
        return "FDR-коррекция не нужна (менее 2 тестов)."

    results = apply_fdr_correction(results)
    changed = 0
    for h in results:
        if "significant_after_fdr" in h:
            if h["significant"] and not h["significant_after_fdr"]:
                changed += 1
            h["significant"] = h["significant_after_fdr"]
            if "p_value_adjusted" in h:
                h["p_value_display"] = f"{h['p_value']} (adj: {h['p_value_adjusted']})"

    state["hypotheses_results"] = results
    if changed:
        return f"FDR-коррекция: {changed} гипотез потеряли значимость."
    return "FDR-коррекция: все значимые результаты подтверждены."


def _tool_write_summary(state: dict, params: dict) -> str:
    from agent.core import agent_write_summary

    llm = state.get("llm")
    results = state.get("hypotheses_results", [])
    if not results:
        return "Ошибка: нет результатов тестов."

    context = "\n".join(
        f"Гипотеза: {h['hypothesis']}\n"
        f"Результат: {'Подтверждена' if h['significant'] else 'Не подтверждена'} (p={h['p_value']})\n"
        f"Интерпретация: {h['interpretation']}\n"
        for h in results
    )
    summary = agent_write_summary(llm, context)
    state["summary"] = summary
    return f"Резюме написано ({len(summary)} символов)."


def _tool_generate_report(state: dict, params: dict) -> str:
    from report.generator import generate_html_report, generate_pdf_report
    from config import LLM_BACKEND

    required = ["data_summary", "structure_analysis", "distributions", "correlations", "demographics",
                 "clusters", "hypotheses_results", "summary"]
    missing = [k for k in required if state.get(k) is None]
    if missing:
        return f"Ошибка: не хватает данных для отчёта: {', '.join(missing)}"

    report_path = generate_html_report(
        data_summary=state["data_summary"],
        structure_analysis=state.get("structure_analysis", ""),
        distributions=state["distributions"],
        correlations=state["correlations"],
        demographics=state["demographics"],
        clusters=state["clusters"],
        hypotheses_results=state["hypotheses_results"],
        summary=state["summary"],
        output_dir=OUTPUT_DIR,
        llm_backend=LLM_BACKEND,
    )
    state["report_path"] = report_path

    pdf_path = generate_pdf_report(report_path, OUTPUT_DIR)
    state["pdf_path"] = pdf_path

    result = f"HTML-отчёт: {report_path}"
    if pdf_path:
        result += f"\nPDF-отчёт: {pdf_path}"
    return result


# ---------------------------------------------------------------------------
# Реестр инструментов
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "load_data",
        "description": "Загрузить и очистить CSV-файл. Определяет типы столбцов, обрабатывает пропуски, кодирует категории.",
        "params_description": "csv_path — путь к файлу (если не указан, берётся из начального состояния)",
        "function": _tool_load_data,
        "required_state": [],
    },
    {
        "name": "describe_structure",
        "description": "Получить описание структуры датасета и содержательный анализ: какие столбцы найдены, какие есть риски качества и что проверять дальше.",
        "params_description": "нет параметров",
        "function": _tool_describe_structure,
        "required_state": ["df"],
    },
    {
        "name": "compute_distributions",
        "description": "Рассчитать распределения уровня доверия к каждому институту (среднее, медиана, стд. откл.) и построить графики.",
        "params_description": "нет параметров",
        "function": _tool_compute_distributions,
        "required_state": ["df"],
    },
    {
        "name": "compute_correlations",
        "description": "Рассчитать корреляционную матрицу между переменными доверия. Найти сильнейшие связи.",
        "params_description": "нет параметров",
        "function": _tool_compute_correlations,
        "required_state": ["df"],
    },
    {
        "name": "analyze_demographics",
        "description": "Проанализировать как демографические переменные (возраст, пол, образование) связаны с уровнем доверия.",
        "params_description": "нет параметров",
        "function": _tool_analyze_demographics,
        "required_state": ["df"],
    },
    {
        "name": "cluster_respondents",
        "description": "Кластеризовать респондентов по профилям доверия (KMeans + PCA). Найти группы с похожими паттернами.",
        "params_description": "нет параметров",
        "function": _tool_cluster_respondents,
        "required_state": ["df"],
    },
    {
        "name": "mine_candidates",
        "description": "Статистический скрининг: автоматически найти сильные корреляции, значимые межгрупповые различия и кластерные паттерны.",
        "params_description": "нет параметров",
        "function": _tool_mine_candidates,
        "required_state": ["df"],
    },
    {
        "name": "formulate_hypotheses",
        "description": "Сформулировать содержательные гипотезы на основе всех найденных паттернов. Использует LLM + статистический fallback.",
        "params_description": "нет параметров",
        "function": _tool_formulate_hypotheses,
        "required_state": ["df", "llm"],
    },
    {
        "name": "test_hypothesis",
        "description": "Проверить гипотезу статистическим тестом (Mann-Whitney, Kruskal-Wallis, Chi-square, Spearman). Передай id гипотезы или 'all'.",
        "params_description": "id — номер гипотезы или 'all' для проверки всех",
        "function": _tool_test_hypothesis,
        "required_state": ["df", "hypotheses"],
    },
    {
        "name": "apply_fdr",
        "description": "Применить FDR-коррекцию Бенджамини-Хохберга для контроля ложноположительных результатов при множественных сравнениях.",
        "params_description": "нет параметров",
        "function": _tool_apply_fdr,
        "required_state": ["hypotheses_results"],
    },
    {
        "name": "write_summary",
        "description": "Написать итоговое резюме исследования на основе всех результатов.",
        "params_description": "нет параметров",
        "function": _tool_write_summary,
        "required_state": ["llm", "hypotheses_results"],
    },
    {
        "name": "generate_report",
        "description": "Сгенерировать финальный HTML/PDF-отчёт со всеми графиками, таблицами и выводами.",
        "params_description": "нет параметров",
        "function": _tool_generate_report,
        "required_state": ["data_summary", "structure_analysis", "distributions", "correlations", "demographics", "clusters", "hypotheses_results", "summary"],
    },
]

TOOL_MAP = {t["name"]: t for t in TOOLS}


def get_tools_description() -> str:
    """Возвращает описание всех инструментов для промпта агента."""
    lines = []
    for i, t in enumerate(TOOLS, 1):
        lines.append(f"{i}. {t['name']} — {t['description']}")
        lines.append(f"   Параметры: {t['params_description']}")
    return "\n".join(lines)


def execute_tool(name: str, state: dict, params: dict) -> str:
    """Выполняет инструмент по имени. Возвращает результат."""
    tool = TOOL_MAP.get(name)
    if not tool:
        return f"Ошибка: неизвестный инструмент '{name}'. Доступные: {', '.join(TOOL_MAP.keys())}"

    # Проверяем зависимости
    missing = [k for k in tool["required_state"] if state.get(k) is None]
    if missing:
        return f"Ошибка: для '{name}' нужны: {', '.join(missing)}. Вызови соответствующие инструменты сначала."

    try:
        return tool["function"](state, params)
    except Exception as e:
        return f"Ошибка при выполнении '{name}': {type(e).__name__}: {e}"
