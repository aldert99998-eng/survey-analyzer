"""
Инструмент проверки гипотез.
Агент вызывает статистические тесты для подтверждения/опровержения гипотез.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from scipy import stats
import re
import warnings
warnings.filterwarnings('ignore')


def _normalize_text(value) -> str:
    """Приводит строку к виду для устойчивого сравнения."""
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().casefold()


def _resolve_column_name(df: pd.DataFrame, raw_name: str | None) -> str | None:
    """Ищет реальное имя столбца по точному или case-insensitive совпадению."""
    if not raw_name:
        return None

    if raw_name in df.columns:
        return raw_name

    target = _normalize_text(raw_name)

    for col in df.columns:
        if _normalize_text(col) == target:
            return col

    # Для доверительных переменных LLM иногда забывает префикс trust_
    if not target.startswith("trust_"):
        for col in df.columns:
            if col.startswith("trust_") and _normalize_text(col.replace("trust_", "")) == target:
                return col
    else:
        stripped = target.replace("trust_", "", 1)
        for col in df.columns:
            if col.startswith("trust_") and _normalize_text(col.replace("trust_", "")) == stripped:
                return col

    return None


def _resolve_group_value(series: pd.Series, raw_value):
    """Подбирает реальное значение группы по данным, а не по догадке LLM."""
    if raw_value is None:
        return None

    unique_values = [val for val in series.dropna().unique().tolist()]
    if not unique_values:
        return None

    for val in unique_values:
        if val == raw_value:
            return val

    target = _normalize_text(raw_value)

    for val in unique_values:
        if _normalize_text(val) == target:
            return val

    # Поддержка вида "Кластер 0" -> 0
    match = re.search(r"-?\d+", target)
    if match:
        target_num = int(match.group())
        for val in unique_values:
            try:
                if int(float(val)) == target_num:
                    return val
            except (TypeError, ValueError):
                continue

    return None


def _normalize_test_type(test_type: str | None) -> str | None:
    """Нормализует имена тестов, которые часто путает LLM."""
    aliases = {
        "t_test": "t_test",
        "ttest": "t_test",
        "t-test": "t_test",
        "welch": "t_test",
        "mann_whitney": "mann_whitney",
        "mann-whitney": "mann_whitney",
        "mannwhitney": "mann_whitney",
        "u_test": "mann_whitney",
        "chi_square": "chi_square",
        "chi-square": "chi_square",
        "chi2": "chi_square",
        "correlation": "correlation",
        "spearman": "correlation",
        "spearman_correlation": "correlation",
        "kruskal_wallis": "kruskal_wallis",
        "kruskal-wallis": "kruskal_wallis",
        "kruskal": "kruskal_wallis",
    }
    return aliases.get(_normalize_text(test_type).replace(" ", "_"))


def normalize_test_spec(df: pd.DataFrame, test_spec: dict) -> dict | None:
    """
    Приводит спецификацию теста к форме, которую понимают статистические функции.
    Возвращает None, если спецификация невалидна и не поддаётся исправлению.
    """
    if not isinstance(test_spec, dict):
        return None

    test_type = _normalize_test_type(test_spec.get("test_type"))
    if not test_type:
        return None

    raw_params = test_spec.get("params", {})
    if not isinstance(raw_params, dict):
        return None

    params = dict(raw_params)

    if test_type in ("t_test", "mann_whitney"):
        if "value_col" in params and "column" not in params:
            params["column"] = params["value_col"]

        column = _resolve_column_name(df, params.get("column"))
        group_col = _resolve_column_name(
            df,
            params.get("group_col") or params.get("group") or params.get("group_column") or params.get("groupby"),
        )
        if not column or not group_col or column == group_col:
            return None

        group1 = _resolve_group_value(df[group_col], params.get("group1"))
        group2 = _resolve_group_value(df[group_col], params.get("group2"))

        if (group1 is None or group2 is None) and df[group_col].dropna().nunique() == 2:
            unique_values = df[group_col].dropna().unique().tolist()
            group1, group2 = unique_values[0], unique_values[1]

        if group1 is None or group2 is None or str(group1) == str(group2):
            return None

        vals1 = pd.to_numeric(df[df[group_col] == group1][column], errors='coerce').dropna()
        vals2 = pd.to_numeric(df[df[group_col] == group2][column], errors='coerce').dropna()
        if len(vals1) < 5 or len(vals2) < 5:
            return None

        return {
            "test_type": test_type,
            "params": {
                "column": column,
                "group_col": group_col,
                "group1": group1,
                "group2": group2,
            },
        }

    if test_type == "chi_square":
        if "column" in params and "col1" not in params:
            params["col1"] = params["column"]
        if "value_col" in params and "col1" not in params:
            params["col1"] = params["value_col"]
        if "group_col" in params and "col2" not in params:
            params["col2"] = params["group_col"]
        if "column1" in params and "col1" not in params:
            params["col1"] = params["column1"]
        if "column2" in params and "col2" not in params:
            params["col2"] = params["column2"]
        if "var1" in params and "col1" not in params:
            params["col1"] = params["var1"]
        if "var2" in params and "col2" not in params:
            params["col2"] = params["var2"]

        col1 = _resolve_column_name(df, params.get("col1"))
        col2 = _resolve_column_name(df, params.get("col2"))
        if not col1 or not col2 or col1 == col2:
            return None

        contingency = pd.crosstab(df[col1], df[col2])
        if contingency.shape[0] < 2 or contingency.shape[1] < 2:
            return None

        return {"test_type": test_type, "params": {"col1": col1, "col2": col2}}

    if test_type == "correlation":
        if "column1" in params and "col1" not in params:
            params["col1"] = params["column1"]
        if "column2" in params and "col2" not in params:
            params["col2"] = params["column2"]
        if "var1" in params and "col1" not in params:
            params["col1"] = params["var1"]
        if "var2" in params and "col2" not in params:
            params["col2"] = params["var2"]

        col1 = _resolve_column_name(df, params.get("col1"))
        col2 = _resolve_column_name(df, params.get("col2"))
        if not col1 or not col2 or col1 == col2:
            return None

        vals1 = pd.to_numeric(df[col1], errors='coerce').dropna()
        vals2 = pd.to_numeric(df[col2], errors='coerce').dropna()
        common_idx = vals1.index.intersection(vals2.index)
        if len(common_idx) < 10:
            return None

        return {"test_type": test_type, "params": {"col1": col1, "col2": col2}}

    if test_type == "kruskal_wallis":
        if "column" in params and "value_col" not in params:
            params["value_col"] = params["column"]

        value_col = _resolve_column_name(df, params.get("value_col"))
        group_col = _resolve_column_name(
            df,
            params.get("group_col") or params.get("group") or params.get("group_column") or params.get("groupby"),
        )
        if not value_col or not group_col or value_col == group_col:
            return None

        valid_groups = 0
        for _, group_data in df.groupby(group_col):
            vals = pd.to_numeric(group_data[value_col], errors='coerce').dropna()
            if len(vals) >= 5:
                valid_groups += 1

        if valid_groups < 2:
            return None

        return {"test_type": test_type, "params": {"value_col": value_col, "group_col": group_col}}

    return None



# ---------------------------------------------------------------------------
# Доверительные интервалы (CI)
# ---------------------------------------------------------------------------

def _bootstrap_ci_diff(arr1: np.ndarray, arr2: np.ndarray, func: str = "median",
                       n_boot: int = 2000, alpha: float = 0.05) -> tuple[float, float]:
    """Bootstrap CI для разницы средних/медиан двух выборок."""
    rng = np.random.default_rng(42)
    diffs = np.empty(n_boot)
    agg = np.median if func == "median" else np.mean
    for i in range(n_boot):
        s1 = rng.choice(arr1, size=len(arr1), replace=True)
        s2 = rng.choice(arr2, size=len(arr2), replace=True)
        diffs[i] = agg(s1) - agg(s2)
    return float(np.percentile(diffs, 100 * alpha / 2)), float(np.percentile(diffs, 100 * (1 - alpha / 2)))


def _fisher_ci_rho(rho: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """CI для коэффициента корреляции через Z-преобразование Фишера."""
    if n < 4:
        return (-1.0, 1.0)
    z = np.arctanh(rho)
    se = 1.0 / np.sqrt(n - 3)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    lo = np.tanh(z - z_crit * se)
    hi = np.tanh(z + z_crit * se)
    return float(lo), float(hi)


def _bootstrap_ci_cramers_v(df: pd.DataFrame, col1: str, col2: str,
                             n_boot: int = 2000, alpha: float = 0.05) -> tuple[float, float]:
    """Bootstrap CI для Cramér's V."""
    rng = np.random.default_rng(42)
    vs = np.empty(n_boot)
    arr1 = df[col1].values
    arr2 = df[col2].values
    n_total = len(arr1)
    for i in range(n_boot):
        sample_idx = rng.choice(n_total, size=n_total, replace=True)
        s1 = arr1[sample_idx]
        s2 = arr2[sample_idx]
        ct = pd.crosstab(pd.Series(s1), pd.Series(s2))
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            vs[i] = 0.0
            continue
        chi2_val = stats.chi2_contingency(ct)[0]
        n = ct.sum().sum()
        min_dim = min(ct.shape) - 1
        vs[i] = np.sqrt(chi2_val / (n * min_dim)) if min_dim > 0 else 0.0
    return float(np.percentile(vs, 100 * alpha / 2)), float(np.percentile(vs, 100 * (1 - alpha / 2)))


def _bootstrap_ci_eta_squared(groups: list, n_boot: int = 2000,
                               alpha: float = 0.05) -> tuple[float, float]:
    """Bootstrap CI для eta-squared (Kruskal-Wallis)."""
    rng = np.random.default_rng(42)
    etas = np.empty(n_boot)
    for i in range(n_boot):
        resampled = [rng.choice(g.values, size=len(g), replace=True) for g in groups]
        try:
            h, _ = stats.kruskal(*resampled)
            n = sum(len(g) for g in resampled)
            k = len(resampled)
            eta = (h - k + 1) / (n - k) if n > k else 0.0
            etas[i] = max(eta, 0.0)
        except Exception:
            etas[i] = 0.0
    return float(np.percentile(etas, 100 * alpha / 2)), float(np.percentile(etas, 100 * (1 - alpha / 2)))


def t_test(df: pd.DataFrame, column: str, group_col: str, group1: str, group2: str) -> dict:
    """T-тест для сравнения двух групп."""
    vals1 = pd.to_numeric(df[df[group_col] == group1][column], errors='coerce').dropna()
    vals2 = pd.to_numeric(df[df[group_col] == group2][column], errors='coerce').dropna()
    
    if len(vals1) < 5 or len(vals2) < 5:
        return {"error": "Слишком мало наблюдений в одной из групп"}
    
    stat, p_value = stats.ttest_ind(vals1, vals2, equal_var=False)
    
    # Размер эффекта (Cohen's d)
    pooled_std = np.sqrt((vals1.std()**2 + vals2.std()**2) / 2)
    cohens_d = (vals1.mean() - vals2.mean()) / pooled_std if pooled_std > 0 else 0
    
    # Доверительный интервал для разницы средних
    diff = vals1.mean() - vals2.mean()
    se = np.sqrt(vals1.var()/len(vals1) + vals2.var()/len(vals2))
    ci_low = diff - 1.96 * se
    ci_high = diff + 1.96 * se
    
    effect_size_label = "малый" if abs(cohens_d) < 0.5 else "средний" if abs(cohens_d) < 0.8 else "большой"
    
    return {
        "test": "t-test (Welch)",
        "group1": f"{group1} (n={len(vals1)}, M={vals1.mean():.2f})",
        "group2": f"{group2} (n={len(vals2)}, M={vals2.mean():.2f})",
        "t_statistic": round(stat, 3),
        "p_value": round(p_value, 5),
        "significant": bool(p_value < 0.05),
        "cohens_d": round(cohens_d, 3),
        "effect_size": effect_size_label,
        "ci_95": [round(ci_low, 3), round(ci_high, 3)],
        "mean_difference": round(diff, 3),
    }


def mann_whitney(df: pd.DataFrame, column: str, group_col: str, group1: str, group2: str) -> dict:
    """Критерий Манна-Уитни (непараметрический аналог t-теста)."""
    vals1 = pd.to_numeric(df[df[group_col] == group1][column], errors='coerce').dropna()
    vals2 = pd.to_numeric(df[df[group_col] == group2][column], errors='coerce').dropna()
    
    if len(vals1) < 5 or len(vals2) < 5:
        return {"error": "Слишком мало наблюдений"}
    
    stat, p_value = stats.mannwhitneyu(vals1, vals2, alternative='two-sided')
    
    # Размер эффекта (rank-biserial correlation)
    n1, n2 = len(vals1), len(vals2)
    r = 1 - (2 * stat) / (n1 * n2)

    # Доверительный интервал для разницы медиан (bootstrap)
    diff_median = float(vals1.median() - vals2.median())
    ci_low, ci_high = _bootstrap_ci_diff(vals1.values, vals2.values, func="median")

    return {
        "test": "Mann-Whitney U",
        "group1": f"{group1} (n={n1}, median={vals1.median():.2f})",
        "group2": f"{group2} (n={n2}, median={vals2.median():.2f})",
        "u_statistic": round(stat, 3),
        "p_value": round(p_value, 5),
        "significant": bool(p_value < 0.05),
        "rank_biserial_r": round(r, 3),
        "median_difference": round(diff_median, 3),
        "ci_95": [round(ci_low, 3), round(ci_high, 3)],
    }


def chi_square(df: pd.DataFrame, col1: str, col2: str) -> dict:
    """Хи-квадрат тест для двух категориальных переменных."""
    contingency = pd.crosstab(df[col1], df[col2])
    
    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        return {"error": "Недостаточно категорий для теста"}
    
    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
    
    # Cramér's V
    n = contingency.sum().sum()
    min_dim = min(contingency.shape) - 1
    cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0
    
    # Доверительный интервал для Cramér's V (bootstrap)
    ci_low_v, ci_high_v = _bootstrap_ci_cramers_v(df, col1, col2)

    return {
        "test": "Chi-square",
        "chi2": round(chi2, 3),
        "p_value": round(p_value, 5),
        "degrees_of_freedom": int(dof),
        "significant": bool(p_value < 0.05),
        "cramers_v": round(cramers_v, 3),
        "effect_size": "малый" if cramers_v < 0.3 else "средний" if cramers_v < 0.5 else "большой",
        "ci_95_cramers_v": [round(ci_low_v, 3), round(ci_high_v, 3)],
    }


def correlation_test(df: pd.DataFrame, col1: str, col2: str) -> dict:
    """Корреляция Спирмена между двумя переменными."""
    vals1 = pd.to_numeric(df[col1], errors='coerce').dropna()
    vals2 = pd.to_numeric(df[col2], errors='coerce').dropna()
    
    common_idx = vals1.index.intersection(vals2.index)
    vals1 = vals1.loc[common_idx]
    vals2 = vals2.loc[common_idx]
    
    if len(vals1) < 10:
        return {"error": "Слишком мало наблюдений"}
    
    rho, p_value = stats.spearmanr(vals1, vals2)

    # Доверительный интервал для rho (формула Фишера)
    n = len(vals1)
    ci_low_rho, ci_high_rho = _fisher_ci_rho(rho, n)

    return {
        "test": "Spearman correlation",
        "rho": round(rho, 3),
        "p_value": round(p_value, 5),
        "significant": bool(p_value < 0.05),
        "n": n,
        "interpretation": "слабая" if abs(rho) < 0.3 else "умеренная" if abs(rho) < 0.6 else "сильная",
        "ci_95": [round(ci_low_rho, 3), round(ci_high_rho, 3)],
    }


def kruskal_wallis(df: pd.DataFrame, value_col: str, group_col: str) -> dict:
    """Критерий Краскела-Уоллиса для сравнения нескольких групп."""
    groups = []
    group_names = []
    
    for name, group_data in df.groupby(group_col):
        vals = pd.to_numeric(group_data[value_col], errors='coerce').dropna()
        if len(vals) >= 5:
            groups.append(vals)
            group_names.append(str(name))
    
    if len(groups) < 2:
        return {"error": "Недостаточно групп с данными"}
    
    stat, p_value = stats.kruskal(*groups)
    
    # Размер эффекта (eta-squared)
    n = sum(len(g) for g in groups)
    k = len(groups)
    eta_sq = (stat - k + 1) / (n - k)
    
    group_stats = {name: {"n": len(g), "median": round(g.median(), 2), "mean": round(g.mean(), 2)}
                   for name, g in zip(group_names, groups)}
    
    # Доверительный интервал для eta-squared (bootstrap)
    ci_low_eta, ci_high_eta = _bootstrap_ci_eta_squared(groups)

    return {
        "test": "Kruskal-Wallis H",
        "h_statistic": round(stat, 3),
        "p_value": round(p_value, 5),
        "significant": bool(p_value < 0.05),
        "eta_squared": round(max(eta_sq, 0), 3),
        "ci_95_eta_squared": [round(ci_low_eta, 3), round(ci_high_eta, 3)],
        "groups": group_stats,
    }


def run_test(df: pd.DataFrame, test_spec: dict) -> dict:
    """
    Универсальная функция запуска теста.
    test_spec = {
        "test_type": "t_test" | "mann_whitney" | "chi_square" | "correlation" | "kruskal_wallis",
        "params": { ... }
    }
    """
    normalized = normalize_test_spec(df, test_spec)
    if not normalized:
        return {"error": "Невалидная спецификация теста"}

    test_type = normalized.get("test_type")
    params = dict(normalized.get("params", {}))

    try:
        if test_type == "t_test":
            return t_test(df, **params)
        elif test_type == "mann_whitney":
            return mann_whitney(df, **params)
        elif test_type == "chi_square":
            return chi_square(df, **params)
        elif test_type == "correlation":
            return correlation_test(df, **params)
        elif test_type == "kruskal_wallis":
            return kruskal_wallis(df, **params)
        else:
            return {"error": f"Неизвестный тест: {test_type}"}
    except Exception as e:
        return {"error": str(e)}


def apply_fdr_correction(results: list, alpha: float = 0.05) -> list:
    """
    Коррекция на множественные сравнения методом Бенджамини-Хохберга (FDR).
    
    Когда проверяем много гипотез одновременно, растёт риск ложноположительных.
    FDR контролирует долю ложных открытий среди всех отклонённых гипотез.
    
    Args:
        results: список результатов гипотез (каждый элемент — dict с ключом 'p_value')
        alpha: уровень значимости (по умолчанию 0.05)
    
    Returns:
        Тот же список, но с добавленными полями p_value_adjusted и significant_after_fdr
    """
    # Собираем p-values
    p_values = []
    valid_indices = []
    
    for i, r in enumerate(results):
        p = r.get("p_value")
        if p is not None and p != "Н/Д":
            try:
                p_values.append(float(p))
                valid_indices.append(i)
            except (ValueError, TypeError):
                pass
    
    if len(p_values) < 2:
        return results  # коррекция не нужна при 0-1 тестах
    
    p_array = np.array(p_values)
    
    # Метод Бенджамини-Хохберга
    n = len(p_array)
    sorted_indices = np.argsort(p_array)
    sorted_p = p_array[sorted_indices]
    
    # Вычисляем скорректированные p-values
    adjusted = np.zeros(n)
    adjusted[sorted_indices[-1]] = sorted_p[-1]
    
    for i in range(n - 2, -1, -1):
        rank = i + 1
        adjusted[sorted_indices[i]] = min(
            adjusted[sorted_indices[i + 1]],
            sorted_p[i] * n / rank
        )
    
    adjusted = np.clip(adjusted, 0, 1)
    
    # Записываем обратно
    for idx_in_pvals, idx_in_results in enumerate(valid_indices):
        results[idx_in_results]["p_value_adjusted"] = round(adjusted[idx_in_pvals], 5)
        results[idx_in_results]["significant_after_fdr"] = bool(adjusted[idx_in_pvals] < alpha)
    
    return results
