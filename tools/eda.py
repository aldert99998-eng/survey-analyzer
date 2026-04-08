"""
Инструмент разведочного анализа (EDA).
Агент вызывает функции для исследования данных.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
import os
warnings.filterwarnings('ignore')

plt.rcParams['font.size'] = 10
plt.rcParams['figure.figsize'] = (10, 6)


def _detect_trust_scale(df: pd.DataFrame, trust_cols: list) -> tuple[float, float]:
    """Определяет диапазон шкалы доверия по данным."""
    vals = df[trust_cols].apply(pd.to_numeric, errors='coerce').values.flatten()
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return 1.0, 5.0
    lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
    # Привязка к типичным шкалам
    for scale_lo, scale_hi in [(0, 10), (1, 10), (1, 7), (1, 5)]:
        if lo >= scale_lo and hi <= scale_hi:
            return float(scale_lo), float(scale_hi)
    return lo, hi


def _select_key_institutions(df: pd.DataFrame, trust_cols: list,
                              group_col: str, max_n: int = 5) -> list:
    """Выбирает наиболее интересные институты: с наибольшей дисперсией средних между группами."""
    if group_col not in df.columns or len(trust_cols) == 0:
        return trust_cols[:max_n]

    spreads = {}
    for col in trust_cols:
        vals = pd.to_numeric(df[col], errors='coerce')
        group_means = df.groupby(group_col).apply(
            lambda g: pd.to_numeric(g[col], errors='coerce').mean()
        ).dropna()
        if len(group_means) >= 2:
            spreads[col] = group_means.max() - group_means.min()

    if not spreads:
        return trust_cols[:max_n]

    sorted_cols = sorted(spreads, key=spreads.get, reverse=True)
    return sorted_cols[:max_n]


def compute_trust_distributions(df: pd.DataFrame, output_dir: str) -> dict:
    """Распределения ответов по доверию к институтам."""
    trust_cols = [c for c in df.columns if c.startswith('trust_') and '_encoded' not in c]
    
    results = {}
    for col in trust_cols:
        inst_name = col.replace('trust_', '')
        vals = pd.to_numeric(df[col], errors='coerce').dropna()
        results[inst_name] = {
            "mean": round(vals.mean(), 2),
            "median": round(vals.median(), 2),
            "std": round(vals.std(), 2),
            "distribution": vals.value_counts().sort_index().to_dict()
        }
    
    # График средних значений доверия
    means = pd.Series({k: v["mean"] for k, v in results.items()}).sort_values()
    fig, ax = plt.subplots(figsize=(12, 8))
    scale_lo, scale_hi = _detect_trust_scale(df, trust_cols)
    midpoint = (scale_lo + scale_hi) / 2
    q1 = scale_lo + (scale_hi - scale_lo) * 0.3
    q3 = scale_lo + (scale_hi - scale_lo) * 0.6
    colors = ['#d32f2f' if v < q1 else '#ff9800' if v < midpoint else '#4caf50' if v < q3 else '#2e7d32' for v in means.values]
    means.plot(kind='barh', ax=ax, color=colors)
    ax.set_xlabel(f'Средний уровень доверия ({int(scale_lo)}-{int(scale_hi)})')
    ax.set_title('Средний уровень доверия к институтам')
    ax.axvline(x=midpoint, color='gray', linestyle='--', alpha=0.5)
    plt.tight_layout()
    path = os.path.join(output_dir, 'trust_means.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return results


def compute_correlations(df: pd.DataFrame, output_dir: str) -> dict:
    """Корреляционная матрица между переменными доверия."""
    trust_cols = [c for c in df.columns if c.startswith('trust_') and '_encoded' not in c]
    
    trust_numeric = df[trust_cols].apply(pd.to_numeric, errors='coerce')
    corr_matrix = trust_numeric.corr()
    
    # Найти топ корреляции
    pairs = []
    for i in range(len(trust_cols)):
        for j in range(i+1, len(trust_cols)):
            r = corr_matrix.iloc[i, j]
            if not np.isnan(r):
                pairs.append({
                    "var1": trust_cols[i].replace('trust_', ''),
                    "var2": trust_cols[j].replace('trust_', ''),
                    "correlation": round(r, 3)
                })
    
    pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)
    
    # Heatmap
    fig, ax = plt.subplots(figsize=(14, 12))
    labels = [c.replace('trust_', '') for c in trust_cols]
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdYlGn', center=0,
                xticklabels=labels, yticklabels=labels, ax=ax,
                annot_kws={"size": 7})
    ax.set_title('Корреляции доверия между институтами')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    path = os.path.join(output_dir, 'correlation_heatmap.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return {
        "top_positive": pairs[:10],
        "top_negative": [p for p in pairs if p["correlation"] < 0][:5],
    }


def compute_demographics_vs_trust(df: pd.DataFrame, output_dir: str) -> dict:
    """Анализ связи демографических переменных с доверием."""
    trust_cols = [c for c in df.columns if c.startswith('trust_') and '_encoded' not in c]
    results = {}
    
    # Age groups
    df['age_numeric'] = pd.to_numeric(df['age'], errors='coerce')
    df['age_group'] = pd.cut(df['age_numeric'], bins=[17, 30, 45, 60, 100],
                             labels=['18-30', '31-45', '46-60', '60+'])
    
    # Trust by age group
    age_trust = {}
    for col in trust_cols:
        inst = col.replace('trust_', '')
        vals = pd.to_numeric(df[col], errors='coerce')
        means_by_age = df.groupby('age_group')[col].apply(
            lambda x: pd.to_numeric(x, errors='coerce').mean()
        ).to_dict()
        age_trust[inst] = {str(k): round(v, 2) for k, v in means_by_age.items() if pd.notna(v)}
    results['trust_by_age'] = age_trust
    
    # Trust by education
    if 'education' in df.columns:
        edu_trust = {}
        for col in trust_cols[:10]:  # top 10 for brevity
            inst = col.replace('trust_', '')
            means_by_edu = df.groupby('education')[col].apply(
                lambda x: pd.to_numeric(x, errors='coerce').mean()
            ).to_dict()
            edu_trust[inst] = {str(k): round(v, 2) for k, v in means_by_edu.items() if pd.notna(v)}
        results['trust_by_education'] = edu_trust
    
    # Trust by gender
    if 'gender' in df.columns:
        gender_trust = {}
        for col in trust_cols:
            inst = col.replace('trust_', '')
            means_by_gender = df.groupby('gender')[col].apply(
                lambda x: pd.to_numeric(x, errors='coerce').mean()
            ).to_dict()
            gender_trust[inst] = {str(k): round(v, 2) for k, v in means_by_gender.items() if pd.notna(v)}
        results['trust_by_gender'] = gender_trust
    
    # Визуализация: доверие по возрастным группам для ключевых институтов
    # Динамически выбираем до 5 институтов с наибольшей дисперсией между возрастными группами
    key_institutions = _select_key_institutions(df, trust_cols, 'age_group', max_n=5)
    
    if key_institutions:
        fig, ax = plt.subplots(figsize=(12, 6))
        plot_data = []
        for col in key_institutions:
            for age_grp in ['18-30', '31-45', '46-60', '60+']:
                subset = df[df['age_group'] == age_grp]
                vals = pd.to_numeric(subset[col], errors='coerce').dropna()
                if len(vals) > 0:
                    plot_data.append({
                        'institution': col.replace('trust_', ''),
                        'age_group': age_grp,
                        'mean_trust': vals.mean()
                    })
        
        plot_df = pd.DataFrame(plot_data)
        if not plot_df.empty:
            pivot = plot_df.pivot(index='institution', columns='age_group', values='mean_trust')
            pivot.plot(kind='bar', ax=ax)
            ax.set_ylabel('Средний уровень доверия')
            ax.set_title('Доверие к институтам по возрастным группам')
            ax.legend(title='Возраст')
            plt.xticks(rotation=30, ha='right')
            plt.tight_layout()
            path = os.path.join(output_dir, 'trust_by_age.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
    
    return results


def perform_clustering(df: pd.DataFrame, output_dir: str, n_clusters_range=(2, 6)) -> dict:
    """Кластеризация респондентов по профилям доверия."""
    trust_cols = [c for c in df.columns if c.startswith('trust_') and '_encoded' not in c]
    
    trust_numeric = df[trust_cols].apply(pd.to_numeric, errors='coerce').fillna(
        df[trust_cols].apply(pd.to_numeric, errors='coerce').median()
    )
    
    # Стандартизация
    scaler = StandardScaler()
    trust_scaled = scaler.fit_transform(trust_numeric)
    
    # Подбор оптимального числа кластеров
    silhouette_scores = {}
    for k in range(n_clusters_range[0], n_clusters_range[1] + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(trust_scaled)
        sil = silhouette_score(trust_scaled, labels)
        silhouette_scores[k] = round(sil, 3)
    
    best_k = max(silhouette_scores, key=silhouette_scores.get)
    
    # Финальная кластеризация
    km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    df['cluster'] = km.fit_predict(trust_scaled)
    
    # PCA для визуализации
    pca = PCA(n_components=2)
    coords = pca.fit_transform(trust_scaled)
    df['pca_x'] = coords[:, 0]
    df['pca_y'] = coords[:, 1]
    
    # Профили кластеров
    cluster_profiles = {}
    for cl in range(best_k):
        cluster_data = df[df['cluster'] == cl]
        profile = {
            "size": len(cluster_data),
            "percent": round(len(cluster_data) / len(df) * 100, 1),
            "mean_trust": {},
            "demographics": {}
        }
        
        for col in trust_cols:
            vals = pd.to_numeric(cluster_data[col], errors='coerce')
            profile["mean_trust"][col.replace('trust_', '')] = round(vals.mean(), 2)
        
        # Демографический профиль
        for demo_col in ['gender', 'education', 'age_group', 'region_type']:
            if demo_col in cluster_data.columns:
                mode = cluster_data[demo_col].mode()
                if len(mode) > 0:
                    profile["demographics"][demo_col] = str(mode.iloc[0])
                    
        # Средний возраст
        if 'age_numeric' in cluster_data.columns:
            profile["demographics"]["mean_age"] = round(
                cluster_data['age_numeric'].dropna().mean(), 1
            )
        
        cluster_profiles[f"Кластер {cl}"] = profile
    
    # Визуализация кластеров
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(df['pca_x'], df['pca_y'], c=df['cluster'],
                        cmap='Set2', alpha=0.5, s=10)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    ax.set_title(f'Кластеры респондентов (K={best_k}, PCA)')
    plt.colorbar(scatter, label='Кластер')
    plt.tight_layout()
    path = os.path.join(output_dir, 'clusters_pca.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Radar chart для профилей кластеров
    # Динамически выбираем институты с наибольшим разбросом между кластерами
    all_insts = list(list(cluster_profiles.values())[0]["mean_trust"].keys()) if cluster_profiles else []
    if all_insts and best_k <= 5:
        # Считаем разброс средних между кластерами для каждого института
        inst_spreads = {}
        for inst in all_insts:
            vals = [p["mean_trust"].get(inst, 0) for p in cluster_profiles.values()]
            inst_spreads[inst] = max(vals) - min(vals)
        key_insts = sorted(inst_spreads, key=inst_spreads.get, reverse=True)[:min(8, len(all_insts))]

        scale_lo, scale_hi = _detect_trust_scale(df, trust_cols)

        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
        angles = np.linspace(0, 2 * np.pi, len(key_insts), endpoint=False).tolist()
        angles += angles[:1]

        colors_list = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
        for idx, (cl_name, profile) in enumerate(cluster_profiles.items()):
            values = [profile["mean_trust"].get(k, 0) for k in key_insts]
            values += values[:1]
            ax.plot(angles, values, 'o-', linewidth=2, label=f'{cl_name} ({profile["percent"]}%)',
                   color=colors_list[idx % len(colors_list)])
            ax.fill(angles, values, alpha=0.1, color=colors_list[idx % len(colors_list)])

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(key_insts, size=8)
        ax.set_ylim(scale_lo, scale_hi)
        ax.set_title('Профили кластеров по доверию')
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        plt.tight_layout()
        path = os.path.join(output_dir, 'cluster_profiles_radar.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
    
    return {
        "optimal_k": best_k,
        "silhouette_scores": silhouette_scores,
        "profiles": cluster_profiles,
        "pca_variance_explained": [round(v, 3) for v in pca.explained_variance_ratio_]
    }
