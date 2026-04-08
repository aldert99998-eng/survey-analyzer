"""Вспомогательные функции pipeline (без циклических импортов)."""

from __future__ import annotations

from config import MAX_HYPOTHESES
from tools.hypothesis import normalize_test_spec
from agent.core import get_fallback_hypotheses


def _hypothesis_signature(hypothesis: dict) -> tuple:
    """Строит сигнатуру для удаления дублей гипотез."""
    params = hypothesis.get("params", {})
    test_type = str(hypothesis.get("test_type"))

    if test_type in {"t_test", "mann_whitney"}:
        return (
            "two_group_comparison",
            str(params.get("column")),
            str(params.get("group_col")),
        )
    if test_type == "kruskal_wallis":
        return (
            test_type,
            str(params.get("value_col")),
            str(params.get("group_col")),
        )
    if test_type in {"correlation", "chi_square"}:
        pair = tuple(sorted([str(params.get("col1")), str(params.get("col2"))]))
        return (test_type,) + pair

    normalized_params = tuple(sorted((str(k), str(v)) for k, v in params.items()))
    return test_type, normalized_params


def normalize_generated_hypotheses(
    df,
    hypotheses: list,
    candidate_fallbacks: list | None = None,
    max_hypotheses: int = MAX_HYPOTHESES,
) -> tuple[list, int]:
    """Проверяет гипотезы от LLM и заменяет невалидные запасными."""
    hypotheses = hypotheses if isinstance(hypotheses, list) else []
    fallback_pool = []
    if candidate_fallbacks:
        fallback_pool.extend(candidate_fallbacks)
    fallback_pool.extend(get_fallback_hypotheses())
    normalized = []
    seen = set()
    dropped_llm = 0

    def add_hypothesis(raw_hypothesis: dict, source: str) -> bool:
        nonlocal dropped_llm
        if not isinstance(raw_hypothesis, dict):
            if source == "llm":
                dropped_llm += 1
            return False
        hypothesis_text = str(raw_hypothesis.get("hypothesis", "")).strip()
        if not hypothesis_text:
            if source == "llm":
                dropped_llm += 1
            return False
        normalized_spec = normalize_test_spec(
            df,
            {"test_type": raw_hypothesis.get("test_type"), "params": raw_hypothesis.get("params", {})},
        )
        if not normalized_spec:
            if source == "llm":
                dropped_llm += 1
            return False
        candidate = {
            "id": len(normalized) + 1,
            "hypothesis": hypothesis_text,
            "reasoning": str(raw_hypothesis.get("reasoning", "")).strip(),
            "test_type": normalized_spec["test_type"],
            "params": normalized_spec["params"],
        }
        signature = _hypothesis_signature(candidate)
        if signature in seen:
            return False
        seen.add(signature)
        normalized.append(candidate)
        return True

    for raw_hypothesis in hypotheses:
        if len(normalized) >= max_hypotheses:
            break
        add_hypothesis(raw_hypothesis, source="llm")

    for fallback_hypothesis in fallback_pool:
        if len(normalized) >= max_hypotheses:
            break
        add_hypothesis(fallback_hypothesis, source="fallback")

    return normalized, dropped_llm
