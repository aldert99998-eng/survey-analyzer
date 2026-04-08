"""
Статистический скрининг кандидатов в гипотезы.
Этот модуль работает БЕЗ LLM — чистая статистика.
Находит самые интересные паттерны, которые потом LLM превращает в гипотезы.
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


def mine_hypothesis_candidates(df: pd.DataFrame) -> list:
    """
    Двухшаговый подход: сначала статистика находит кандидатов,
    потом LLM вербализует их в содержательные гипотезы.
    
    Это снижает риск галлюцинаций — LLM не придумывает паттерны,
    а объясняет те, что реально есть в данных.
    """
    candidates = []
    
    trust_cols = [c for c in df.columns if c.startswith('trust_') and '_encoded' not in c]
    # Автоопределение всех демографических и поведенческих переменных
    skip_cols = set(trust_cols) | {'pca_x', 'pca_y', 'age_numeric'}
    skip_suffixes = ('_encoded',)
    demo_cols = []
    continuous_extra = []  # непрерывные нетрастовые переменные для корреляций
    for col in df.columns:
        if col in skip_cols or col == 'cluster':
            continue
        if any(col.endswith(s) for s in skip_suffixes):
            continue
        if 'id' in col.lower() and df[col].nunique() > len(df) * 0.9:
            continue
        nunique = df[col].nunique()
        # Категориальные/группирующие переменные (до 30 уникальных значений)
        if nunique <= 30 and nunique >= 2:
            demo_cols.append(col)
        # Непрерывные переменные для корреляционного майнинга
        numeric_ratio = pd.to_numeric(df[col], errors='coerce').notna().mean()
        if numeric_ratio > 0.8 and nunique > 5:
            continuous_extra.append(col)
    
    # === 1. Сильные корреляции между институтами доверия ===
    trust_numeric = df[trust_cols].apply(pd.to_numeric, errors='coerce')
    corr = trust_numeric.corr(method='spearman')
    
    for i in range(len(trust_cols)):
        for j in range(i + 1, len(trust_cols)):
            r = corr.iloc[i, j]
            if abs(r) > 0.5:  # только сильные
                candidates.append({
                    "type": "correlation",
                    "var1": trust_cols[i],
                    "var2": trust_cols[j],
                    "strength": round(r, 3),
                    "description": f"Корреляция r={r:.2f} между {trust_cols[i]} и {trust_cols[j]}"
                })
    
    # Сортируем по силе корреляции
    candidates_corr = sorted(
        [c for c in candidates if c["type"] == "correlation"],
        key=lambda x: abs(x["strength"]), reverse=True
    )[:5]  # топ-5
    
    # === 2. Различия между демографическими группами ===
    candidates_group = []
    
    for demo in demo_cols:
        groups = df[demo].dropna().unique()
        if len(groups) < 2 or len(groups) > 10:
            continue
        
        for trust_col in trust_cols:
            vals = pd.to_numeric(df[trust_col], errors='coerce')
            
            # Kruskal-Wallis для проверки различий
            group_data = []
            group_names = []
            for g in groups:
                gd = vals[df[demo] == g].dropna()
                if len(gd) >= 20:
                    group_data.append(gd)
                    group_names.append(str(g))
            
            if len(group_data) >= 2:
                try:
                    stat, p = stats.kruskal(*group_data)
                    if p < 0.01:  # только значимые
                        # Считаем eta-squared как меру эффекта
                        n = sum(len(g) for g in group_data)
                        k = len(group_data)
                        eta_sq = (stat - k + 1) / (n - k) if n > k else 0
                        
                        if eta_sq > 0.01:  # отсекаем совсем мелкие эффекты
                            # Находим группы с макс и мин средним
                            means = {name: gd.mean() for name, gd in zip(group_names, group_data)}
                            max_group = max(means, key=means.get)
                            min_group = min(means, key=means.get)
                            
                            candidates_group.append({
                                "type": "group_difference",
                                "trust_var": trust_col,
                                "demo_var": demo,
                                "p_value": round(p, 5),
                                "eta_squared": round(eta_sq, 4),
                                "max_group": f"{max_group} (M={means[max_group]:.2f})",
                                "min_group": f"{min_group} (M={means[min_group]:.2f})",
                                "description": f"{trust_col} различается по {demo}: "
                                              f"макс у {max_group} ({means[max_group]:.2f}), "
                                              f"мин у {min_group} ({means[min_group]:.2f}), "
                                              f"eta²={eta_sq:.3f}"
                            })
                except Exception:
                    pass
    
    # Топ-10 по силе эффекта
    candidates_group = sorted(candidates_group, key=lambda x: x["eta_squared"], reverse=True)[:10]
    
    # === 3. Различия между кластерами ===
    candidates_cluster = []
    
    if 'cluster' in df.columns:
        clusters = df['cluster'].unique()
        
        for trust_col in trust_cols:
            vals = pd.to_numeric(df[trust_col], errors='coerce')
            cluster_means = {}
            
            for cl in clusters:
                cl_vals = vals[df['cluster'] == cl].dropna()
                if len(cl_vals) > 0:
                    cluster_means[int(cl)] = round(cl_vals.mean(), 2)
            
            if cluster_means:
                spread = max(cluster_means.values()) - min(cluster_means.values())
                if spread > 0.5:  # заметная разница
                    candidates_cluster.append({
                        "type": "cluster_difference",
                        "trust_var": trust_col,
                        "cluster_means": cluster_means,
                        "spread": round(spread, 2),
                        "description": f"{trust_col}: разброс между кластерами = {spread:.2f}, "
                                      f"средние = {cluster_means}"
                    })
        
        candidates_cluster = sorted(candidates_cluster, key=lambda x: x["spread"], reverse=True)[:5]
    
    # === 4. Корреляции непрерывных переменных с доверием ===
    candidates_continuous = []
    for extra_col in continuous_extra:
        if extra_col in [c for c in trust_cols]:
            continue  # уже покрыто в секции 1
        extra_vals = pd.to_numeric(df[extra_col], errors='coerce')
        for trust_col in trust_cols:
            trust_vals = pd.to_numeric(df[trust_col], errors='coerce')
            common = extra_vals.notna() & trust_vals.notna()
            if common.sum() < 30:
                continue
            try:
                r, p = stats.spearmanr(extra_vals[common], trust_vals[common])
                if abs(r) > 0.3 and p < 0.01:
                    candidates_continuous.append({
                        "type": "correlation",
                        "var1": extra_col,
                        "var2": trust_col,
                        "strength": round(r, 3),
                        "description": f"Корреляция r={r:.2f} между {extra_col} и {trust_col}"
                    })
            except Exception:
                pass

    candidates_continuous = sorted(
        candidates_continuous, key=lambda x: abs(x["strength"]), reverse=True
    )[:5]

    # === 5. Interaction effects (модерация) ===
    # Проверяем: различается ли эффект демографической переменной на доверие
    # в зависимости от другой переменной (например, эффект образования на доверие к СМИ
    # сильнее у молодых, чем у пожилых)
    candidates_interactions = []
    moderators = [c for c in demo_cols if df[c].nunique() <= 5 and df[c].nunique() >= 2]
    focal_vars = [c for c in demo_cols if c != moderators[0]] if moderators else []

    for moderator in moderators[:3]:  # Ограничиваем чтобы не взорвать по времени
        mod_groups = df[moderator].dropna().unique()
        if len(mod_groups) < 2 or len(mod_groups) > 5:
            continue
        for focal in focal_vars[:3]:
            if focal == moderator:
                continue
            for trust_col in trust_cols[:10]:  # Топ институтов
                # Считаем eta-squared для focal внутри каждой группы moderator
                etas_by_mod = {}
                for mg in mod_groups:
                    sub = df[df[moderator] == mg]
                    focal_groups = sub[focal].dropna().unique()
                    if len(focal_groups) < 2:
                        continue
                    group_data = []
                    for fg in focal_groups:
                        vals = pd.to_numeric(sub[sub[focal] == fg][trust_col], errors='coerce').dropna()
                        if len(vals) >= 10:
                            group_data.append(vals)
                    if len(group_data) >= 2:
                        try:
                            h, p = stats.kruskal(*group_data)
                            n = sum(len(g) for g in group_data)
                            k = len(group_data)
                            eta = (h - k + 1) / (n - k) if n > k else 0
                            etas_by_mod[str(mg)] = max(eta, 0)
                        except Exception:
                            pass

                if len(etas_by_mod) >= 2:
                    eta_vals = list(etas_by_mod.values())
                    eta_spread = max(eta_vals) - min(eta_vals)
                    if eta_spread > 0.02:  # Заметное различие в силе эффекта
                        max_mod = max(etas_by_mod, key=etas_by_mod.get)
                        min_mod = min(etas_by_mod, key=etas_by_mod.get)
                        candidates_interactions.append({
                            "type": "interaction",
                            "trust_var": trust_col,
                            "focal_var": focal,
                            "moderator": moderator,
                            "eta_spread": round(eta_spread, 4),
                            "details": etas_by_mod,
                            "description": (
                                f"Эффект {focal} на {trust_col} модерируется {moderator}: "
                                f"сильнее у '{max_mod}' (η²={etas_by_mod[max_mod]:.3f}), "
                                f"слабее у '{min_mod}' (η²={etas_by_mod[min_mod]:.3f})"
                            ),
                        })

    candidates_interactions = sorted(
        candidates_interactions, key=lambda x: x["eta_spread"], reverse=True
    )[:5]

    # === Собираем всё ===
    all_candidates = (
        candidates_corr + candidates_continuous + candidates_group
        + candidates_cluster + candidates_interactions
    )

    return all_candidates


def format_candidates_for_llm(candidates: list) -> str:
    """Форматирует кандидатов для передачи в LLM."""
    text = "Статистический скрининг нашёл следующие паттерны в данных:\n\n"
    
    for i, c in enumerate(candidates, 1):
        text += f"{i}. [{c['type']}] {c['description']}\n"
    
    return text


def build_candidate_fallback_hypotheses(candidates: list, max_hypotheses: int = 6) -> list:
    """
    Строит тестируемые гипотезы напрямую из statistical candidate mining.
    Используется как датасет-независимый fallback, если LLM вернул невалидный JSON
    или гипотезы с несуществующими столбцами/значениями.
    """
    hypotheses = []

    def add(item: dict):
        if len(hypotheses) >= max_hypotheses:
            return
        item = dict(item)
        item["id"] = len(hypotheses) + 1
        hypotheses.append(item)

    for candidate in candidates:
        ctype = candidate.get("type")

        if ctype == "correlation":
            var1 = candidate.get("var1")
            var2 = candidate.get("var2")
            strength = candidate.get("strength")
            if var1 and var2:
                add({
                    "hypothesis": (
                        f"Связь между {var1.replace('trust_', '')} и "
                        f"{var2.replace('trust_', '')} статистически выражена."
                    ),
                    "reasoning": f"Скрининг нашёл сильную корреляцию r={strength}.",
                    "test_type": "correlation",
                    "params": {"col1": var1, "col2": var2},
                })

        elif ctype == "group_difference":
            trust_var = candidate.get("trust_var")
            demo_var = candidate.get("demo_var")
            max_group = str(candidate.get("max_group", "")).split(" (")[0]
            min_group = str(candidate.get("min_group", "")).split(" (")[0]
            if trust_var and demo_var:
                add({
                    "hypothesis": (
                        f"Показатель {trust_var.replace('trust_', '')} различается по "
                        f"{demo_var}: максимум у '{max_group}', минимум у '{min_group}'."
                    ),
                    "reasoning": (
                        f"Скрининг нашёл межгрупповое различие по {demo_var} "
                        f"с eta²={candidate.get('eta_squared')}."
                    ),
                    "test_type": "kruskal_wallis",
                    "params": {"value_col": trust_var, "group_col": demo_var},
                })

        elif ctype == "cluster_difference":
            trust_var = candidate.get("trust_var")
            if trust_var:
                add({
                    "hypothesis": (
                        f"Показатель {trust_var.replace('trust_', '')} различается "
                        f"между кластерами респондентов."
                    ),
                    "reasoning": (
                        "Кластерный скрининг показал заметный разброс средних "
                        f"между кластерами: {candidate.get('cluster_means')}."
                    ),
                    "test_type": "kruskal_wallis",
                    "params": {"value_col": trust_var, "group_col": "cluster"},
                })

        if len(hypotheses) >= max_hypotheses:
            break

    return hypotheses
