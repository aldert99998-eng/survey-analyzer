"""
Инструмент предобработки данных.
Агент вызывает этот модуль для очистки и подготовки CSV.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
import json
import warnings
warnings.filterwarnings('ignore')


def load_and_describe(filepath: str) -> dict:
    """Загружает CSV и возвращает описание структуры данных."""
    df = pd.read_csv(filepath, encoding='utf-8-sig')
    
    description = {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
        "dtypes": {col: str(df[col].dtype) for col in df.columns},
        "missing_counts": df.isnull().sum().to_dict(),
        "missing_percent": (df.isnull().sum() / len(df) * 100).round(1).to_dict(),
        "sample_values": {col: df[col].dropna().head(5).tolist() for col in df.columns[:20]},
    }
    return df, description


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Автоматическая очистка данных:
    - определение типов столбцов
    - обработка мусорных значений
    - заполнение пропусков
    - кодирование категорий
    """
    log = {"actions": [], "columns_info": {}}
    df_clean = df.copy()
    
    # --- 1. Определяем типы столбцов ---
    numeric_cols = []
    categorical_cols = []
    id_cols = []
    
    for col in df_clean.columns:
        # Пропускаем ID-столбцы
        if 'id' in col.lower() and df_clean[col].nunique() > len(df_clean) * 0.9:
            id_cols.append(col)
            continue
        
        # Пробуем привести к числовому типу
        temp = pd.to_numeric(df_clean[col], errors='coerce')
        non_null_original = df_clean[col].dropna().shape[0]
        non_null_numeric = temp.dropna().shape[0]
        
        if non_null_original > 0 and non_null_numeric / non_null_original > 0.8:
            numeric_cols.append(col)
        else:
            unique_count = df_clean[col].nunique()
            if unique_count <= 30:  # категориальный
                categorical_cols.append(col)
            else:
                categorical_cols.append(col)
    
    log["columns_info"] = {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "id": id_cols,
    }
    
    # --- 2. Очищаем числовые столбцы ---
    for col in numeric_cols:
        # Заменяем мусорные значения на NaN
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        
        # Автоопределение шкалы и замена выбросов
        col_vals = df_clean[col].dropna()
        if len(col_vals) == 0:
            continue
        # Пробуем типичные шкалы: 1-5, 1-7, 1-10, 0-10
        detected_scale = None
        for lo, hi in [(1, 5), (1, 7), (0, 10), (1, 10)]:
            if col_vals.between(lo, hi).mean() > 0.9:
                detected_scale = (lo, hi)
                break
        if detected_scale:
            lo, hi = detected_scale
            outliers = ~df_clean[col].between(lo, hi) & df_clean[col].notna()
            if outliers.sum() > 0:
                df_clean.loc[outliers, col] = np.nan
                log["actions"].append(f"{col}: заменено {outliers.sum()} выбросов на NaN (шкала {lo}-{hi})")
        
        # Заполняем пропуски медианой
        n_missing = df_clean[col].isnull().sum()
        if n_missing > 0:
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
            log["actions"].append(f"{col}: заполнено {n_missing} пропусков медианой ({median_val})")
    
    # --- 3. Очищаем категориальные столбцы ---
    for col in categorical_cols:
        # Заменяем пустые строки и мусор на NaN
        df_clean[col] = df_clean[col].replace(['', 'н/д', 'отказ', '-', 'N/A', 'не знаю'], np.nan)
        df_clean[col] = df_clean[col].str.strip() if df_clean[col].dtype == 'object' else df_clean[col]
        
        # Заполняем пропуски модой
        n_missing = df_clean[col].isnull().sum()
        if n_missing > 0:
            mode_val = df_clean[col].mode()
            if len(mode_val) > 0:
                df_clean[col].fillna(mode_val[0], inplace=True)
                log["actions"].append(f"{col}: заполнено {n_missing} пропусков модой ({mode_val[0]})")
    
    # --- 4. Создаём числовые кодировки для категорий ---
    encodings = {}
    for col in categorical_cols:
        unique_vals = df_clean[col].dropna().unique()
        
        # Для порядковых шкал — ручное кодирование
        ordinal_mappings = {
            'education': {
                'Неполное среднее': 1, 'Среднее общее': 2, 'Среднее специальное': 3,
                'Незаконченное высшее': 4, 'Высшее': 5, 'Два и более высших / учёная степень': 6
            },
            'income': {
                'До 20 000 руб.': 1, '20 000 - 40 000 руб.': 2, '40 000 - 70 000 руб.': 3,
                '70 000 - 100 000 руб.': 4, '100 000 - 150 000 руб.': 5, 'Свыше 150 000 руб.': 6,
                'Отказ от ответа': np.nan
            },
        }
        
        matched = False
        for key, mapping in ordinal_mappings.items():
            if key in col.lower():
                df_clean[f'{col}_encoded'] = df_clean[col].map(mapping)
                encodings[col] = mapping
                matched = True
                break
        
        if not matched and len(unique_vals) <= 10:
            # Label encoding для остальных
            mapping = {val: idx for idx, val in enumerate(sorted(unique_vals))}
            df_clean[f'{col}_encoded'] = df_clean[col].map(mapping)
            encodings[col] = mapping
    
    log["encodings"] = {k: str(v) for k, v in encodings.items()}
    log["final_shape"] = df_clean.shape
    
    return df_clean, log


def _detect_non_trust_columns(df: pd.DataFrame) -> tuple[list, list]:
    """Автоопределение демографических и поведенческих переменных."""
    trust_cols = {c for c in df.columns if c.startswith('trust_')}
    skip_suffixes = ('_encoded', '_numeric', 'pca_x', 'pca_y', 'cluster')
    id_cols = {c for c in df.columns
               if 'id' in c.lower() and df[c].nunique() > len(df) * 0.9}

    demo_keywords = {'age', 'gender', 'sex', 'education', 'income', 'region',
                     'settlement', 'marital', 'employment', 'occupation', 'city'}
    behavioral_keywords = {'religio', 'political', 'news', 'protest', 'internet',
                           'social_media', 'volunteer', 'vote', 'party', 'ideology',
                           'satisfaction', 'source', 'media'}

    demo = []
    behavioral = []
    for col in df.columns:
        if col in trust_cols or col in id_cols:
            continue
        if any(col.endswith(s) for s in skip_suffixes):
            continue
        low = col.lower()
        if any(kw in low for kw in demo_keywords):
            demo.append(col)
        elif any(kw in low for kw in behavioral_keywords):
            behavioral.append(col)
        elif df[col].nunique() <= 30 and col not in ('cluster',):
            behavioral.append(col)
    return demo, behavioral


def get_column_summary(df: pd.DataFrame) -> str:
    """Краткое текстовое описание датасета для агента."""
    trust_cols = [c for c in df.columns if 'trust_' in c and '_encoded' not in c]
    demo_cols, behavioral_cols = _detect_non_trust_columns(df)

    summary = f"Датасет: {df.shape[0]} респондентов, {df.shape[1]} столбцов.\n"
    summary += f"Демографические переменные: {', '.join(demo_cols) if demo_cols else '(не найдены)'}\n"
    if behavioral_cols:
        summary += f"Поведенческие/контекстные переменные: {', '.join(behavioral_cols)}\n"
    summary += f"Переменные доверия ({len(trust_cols)} институтов): {', '.join([c.replace('trust_', '') for c in trust_cols])}\n"

    # Средние значения доверия
    trust_numeric = df[trust_cols].apply(pd.to_numeric, errors='coerce')
    trust_means = trust_numeric.mean().sort_values(ascending=False)
    top5 = [f"{c.replace('trust_', '')}: {v:.2f}" for c, v in trust_means.head(5).items()]
    bottom5 = [f"{c.replace('trust_', '')}: {v:.2f}" for c, v in trust_means.tail(5).items()]
    summary += f"\nТоп-5 по доверию: {', '.join(top5)}\n"
    summary += f"Анти-топ-5: {', '.join(bottom5)}\n"

    # Диапазон шкалы
    all_vals = trust_numeric.values.flatten()
    all_vals = all_vals[~np.isnan(all_vals)]
    if len(all_vals) > 0:
        summary += f"Шкала доверия: от {int(np.nanmin(all_vals))} до {int(np.nanmax(all_vals))}\n"

    return summary
