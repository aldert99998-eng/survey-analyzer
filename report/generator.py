"""
Генератор HTML-отчёта.
Собирает результаты всех этапов в читаемый документ.
"""

from __future__ import annotations

import os
import base64
import html
import re
import shutil
import subprocess
from pathlib import Path


def image_to_base64(path: str) -> str:
    """Конвертирует изображение в base64 для встраивания в HTML."""
    if os.path.exists(path):
        with open(path, 'rb') as f:
            return base64.b64encode(f.read()).decode()
    return ""


def _clean_inline_markdown(text: str) -> str:
    """Убирает типичный markdown-шум из ответов LLM."""
    if not text:
        return ""

    cleaned = str(text)
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__(.*?)__", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]*)`", r"\1", cleaned)
    cleaned = cleaned.replace("\\n", "\n")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _shift_heading_html(line: str, heading_base: int) -> str:
    """Смещает HTML-заголовок на уровень ниже внутри секции."""
    match = re.match(r"<h([1-6])>(.*)</h\1>", line, flags=re.IGNORECASE)
    if not match:
        return line

    current_level = int(match.group(1))
    content = match.group(2)
    target_level = min(6, max(heading_base, current_level + (heading_base - 2)))
    return f"<h{target_level}>{content}</h{target_level}>"


def format_llm_block(text: str, heading_base: int = 2, skip_heading_prefixes: tuple[str, ...] = ()) -> str:
    """Преобразует plain text / markdown-подобный ответ LLM в HTML-фрагмент."""
    if not text:
        return "<p>Н/Д</p>"

    text = str(text).strip()

    parts = []
    in_list = False

    def close_list():
        nonlocal in_list
        if in_list:
            parts.append("</ul>")
            in_list = False

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            close_list()
            continue

        if re.fullmatch(r"[-*_]{3,}", line):
            close_list()
            continue

        if line.startswith("<") and ">" in line:
            close_list()
            shifted = _shift_heading_html(line, heading_base)
            if re.match(r"<h[1-6]>", shifted, flags=re.IGNORECASE):
                plain_heading = re.sub(r"<[^>]+>", "", shifted).strip()
                normalized = _clean_inline_markdown(plain_heading).casefold()
                if any(normalized.startswith(prefix.casefold()) for prefix in skip_heading_prefixes):
                    continue
            parts.append(shifted)
            continue

        clean_line = _clean_inline_markdown(line)
        if not clean_line:
            close_list()
            continue

        normalized = clean_line.casefold()
        if any(normalized.startswith(prefix.casefold()) for prefix in skip_heading_prefixes):
            close_list()
            continue

        if line.startswith("### "):
            close_list()
            level = min(6, heading_base + 1)
            parts.append(f"<h{level}>{html.escape(_clean_inline_markdown(line[4:]))}</h{level}>")
            continue
        if line.startswith("## "):
            close_list()
            parts.append(f"<h{heading_base}>{html.escape(_clean_inline_markdown(line[3:]))}</h{heading_base}>")
            continue
        if line.startswith("# "):
            close_list()
            parts.append(f"<h{heading_base}>{html.escape(_clean_inline_markdown(line[2:]))}</h{heading_base}>")
            continue
        if line.startswith("- ") or line.startswith("* "):
            if not in_list:
                parts.append("<ul>")
                in_list = True
            parts.append(f"<li>{html.escape(_clean_inline_markdown(line[2:]))}</li>")
            continue
        if re.match(r"^\d+\.\s+", line):
            close_list()
            parts.append(f"<p><strong>{html.escape(clean_line)}</strong></p>")
            continue

        close_list()
        parts.append(f"<p>{html.escape(clean_line)}</p>")

    close_list()
    return "\n".join(parts) if parts else "<p>Н/Д</p>"


def format_compact_text(text: str) -> str:
    """Форматирует короткий многострочный текст для ячеек таблицы."""
    if not text:
        return "Н/Д"

    lines = []
    for raw_line in str(text).splitlines():
        clean_line = _clean_inline_markdown(raw_line)
        if clean_line:
            lines.append(html.escape(clean_line))

    return "<br>".join(lines) if lines else "Н/Д"


def generate_pdf_report(html_path: str, output_dir: str) -> str | None:
    """Генерирует PDF из HTML через headless Chrome, если он доступен."""
    browser = (
        shutil.which("google-chrome")
        or shutil.which("google-chrome-stable")
        or shutil.which("chromium")
        or shutil.which("chromium-browser")
    )
    if not browser:
        return None

    pdf_path = os.path.join(output_dir, "report.pdf")
    html_uri = Path(html_path).resolve().as_uri()

    cmd = [
        browser,
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_uri,
    ]

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except Exception:
        return None

    return pdf_path if os.path.exists(pdf_path) else None


def generate_html_report(
    data_summary: str,
    structure_analysis: str,
    distributions: dict,
    correlations: dict,
    demographics: dict,
    clusters: dict,
    hypotheses_results: list,
    summary: str,
    output_dir: str,
    llm_backend: str = "",
) -> str:
    """Генерирует полный HTML-отчёт."""
    structure_analysis_html = format_llm_block(structure_analysis, heading_base=3)
    summary_html = format_llm_block(
        summary,
        heading_base=3,
        skip_heading_prefixes=("итоговое резюме",),
    )
    
    # Встраиваем графики
    images = {}
    for img_name in ['trust_means.png', 'correlation_heatmap.png', 'trust_by_age.png',
                      'clusters_pca.png', 'cluster_profiles_radar.png']:
        path = os.path.join(output_dir, img_name)
        b64 = image_to_base64(path)
        if b64:
            images[img_name] = f'<img src="data:image/png;base64,{b64}" style="max-width:100%; margin: 20px 0;">'
        else:
            images[img_name] = '<p><em>[График не найден]</em></p>'
    
    # Таблица результатов проверки гипотез
    hyp_rows = ""
    for h in hypotheses_results:
        status = "✅ Подтверждена" if h.get("significant") else "❌ Не подтверждена"
        color = "#e8f5e9" if h.get("significant") else "#fce4ec"
        interpretation_html = format_compact_text(h.get('interpretation', 'Н/Д'))

        # Извлекаем CI из raw_result
        raw = h.get("raw_result", {})
        ci = raw.get("ci_95") or raw.get("ci_95_cramers_v") or raw.get("ci_95_eta_squared")
        ci_str = f"[{ci[0]}, {ci[1]}]" if isinstance(ci, (list, tuple)) and len(ci) == 2 else "Н/Д"

        # p-value с FDR-adjusted если есть
        p_display = h.get("p_value_display", h.get("p_value", "Н/Д"))

        hyp_rows += f"""
        <tr style="background: {color};">
            <td style="padding: 12px; border: 1px solid #ddd;">{h.get('hypothesis', 'Н/Д')}</td>
            <td style="padding: 12px; border: 1px solid #ddd; text-align: center;">{status}</td>
            <td style="padding: 12px; border: 1px solid #ddd;">{h.get('test_name', 'Н/Д')}</td>
            <td style="padding: 12px; border: 1px solid #ddd; text-align: center;">{p_display}</td>
            <td style="padding: 12px; border: 1px solid #ddd;">{h.get('effect_size', 'Н/Д')}</td>
            <td style="padding: 12px; border: 1px solid #ddd; text-align: center;">{ci_str}</td>
            <td style="padding: 12px; border: 1px solid #ddd;">{interpretation_html}</td>
        </tr>"""
    
    # Cluster profiles table
    cluster_rows = ""
    if clusters and "profiles" in clusters:
        for cl_name, profile in clusters["profiles"].items():
            trust_vals = profile.get("mean_trust", {})
            top_trust = sorted(trust_vals.items(), key=lambda x: x[1], reverse=True)[:3]
            low_trust = sorted(trust_vals.items(), key=lambda x: x[1])[:3]
            demo = profile.get("demographics", {})
            
            cluster_rows += f"""
            <tr>
                <td style="padding: 10px; border: 1px solid #ddd;"><strong>{cl_name}</strong></td>
                <td style="padding: 10px; border: 1px solid #ddd;">{profile.get('size', 'Н/Д')} ({profile.get('percent', 'Н/Д')}%)</td>
                <td style="padding: 10px; border: 1px solid #ddd;">{', '.join(f'{k}: {v}' for k, v in top_trust)}</td>
                <td style="padding: 10px; border: 1px solid #ddd;">{', '.join(f'{k}: {v}' for k, v in low_trust)}</td>
                <td style="padding: 10px; border: 1px solid #ddd;">Возраст: {demo.get('mean_age', 'Н/Д')}, {demo.get('gender', '')}, {demo.get('education', '')}</td>
            </tr>"""
    
    html = f"""<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <title>Анализ доверия населения к социальным институтам</title>
    <style>
        @page {{
            size: A4;
            margin: 14mm;
        }}
        body {{
            font-family: 'Segoe UI', Tahoma, sans-serif;
            max-width: 1100px;
            margin: 0 auto;
            padding: 40px 20px;
            background: #fafafa;
            color: #333;
            line-height: 1.6;
        }}
        h1 {{
            color: #1a237e;
            border-bottom: 3px solid #3f51b5;
            padding-bottom: 15px;
        }}
        h2 {{
            color: #283593;
            margin-top: 40px;
            border-left: 4px solid #3f51b5;
            padding-left: 15px;
        }}
        h3 {{
            color: #455a64;
        }}
        .section {{
            background: white;
            padding: 25px;
            margin: 20px 0;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        table {{
            border-collapse: collapse;
            width: 100%;
            margin: 15px 0;
        }}
        th {{
            background: #3f51b5;
            color: white;
            padding: 12px;
            text-align: left;
        }}
        .highlight {{
            background: #e8eaf6;
            padding: 15px;
            border-radius: 5px;
            margin: 15px 0;
            border-left: 4px solid #3f51b5;
        }}
        .metric {{
            display: inline-block;
            background: #e8f5e9;
            padding: 8px 16px;
            border-radius: 20px;
            margin: 5px;
            font-weight: bold;
        }}
        img {{
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.15);
        }}
        .section, table, img {{
            break-inside: avoid;
            page-break-inside: avoid;
        }}
    </style>
</head>
<body>

<h1>📊 Автоанализ: Доверие населения к социальным институтам</h1>
<p><em>Отчёт сгенерирован автоматически AI-агентом</em></p>

<div class="section">
<h2>1. Описание данных</h2>
<pre style="background: #f5f5f5; padding: 15px; border-radius: 5px; overflow-x: auto;">{data_summary}</pre>
</div>

<div class="section">
<h2>2. Анализ структуры данных (агент)</h2>
<div>{structure_analysis_html}</div>
</div>

<div class="section">
<h2>3. Распределения уровня доверия</h2>
<p>Средний уровень доверия к каждому институту по шкале от 1 (совсем не доверяю) до 5 (полностью доверяю):</p>
{images.get('trust_means.png', '')}
</div>

<div class="section">
<h2>4. Корреляции между институтами</h2>
<p>Матрица корреляций показывает, какие институты воспринимаются населением как связанные:</p>
{images.get('correlation_heatmap.png', '')}

<h3>Топ-5 сильнейших связей:</h3>
<ul>
{''.join(f'<li><strong>{p["var1"]}</strong> ↔ <strong>{p["var2"]}</strong>: r = {p["correlation"]}</li>' for p in correlations.get("top_positive", [])[:5])}
</ul>
</div>

<div class="section">
<h2>5. Доверие по демографическим группам</h2>
{images.get('trust_by_age.png', '')}
</div>

<div class="section">
<h2>6. Кластеры респондентов</h2>
<p>Алгоритм кластеризации выделил <strong>{clusters.get('optimal_k', 'Н/Д')}</strong> групп респондентов с различными профилями доверия:</p>
{images.get('clusters_pca.png', '')}

<h3>Профили кластеров</h3>
{images.get('cluster_profiles_radar.png', '')}

<table>
<tr>
    <th>Кластер</th><th>Размер</th><th>Доверяют больше всего</th><th>Доверяют меньше всего</th><th>Демографический профиль</th>
</tr>
{cluster_rows}
</table>
</div>

<div class="section">
<h2>7. Проверка гипотез</h2>
<table>
<tr>
    <th>Гипотеза</th><th>Статус</th><th>Тест</th><th>p-value</th><th>Размер эффекта</th><th>95% CI</th><th>Интерпретация</th>
</tr>
{hyp_rows}
</table>
</div>

<div class="section">
<h2>8. Итоговое резюме</h2>
{summary_html}
</div>

<div class="section">
<h2>9. Методология</h2>
<h3>Архитектура системы</h3>
<p>Анализ проведён <strong>AI-агентом</strong> на базе LLM ({llm_backend or "LLM"}), который самостоятельно
решает какие инструменты вызвать, в каком порядке провести анализ, какие гипотезы сформулировать и проверить.
Агент работает в цикле ReAct (Reasoning + Acting): на каждом шаге он рассуждает о текущем состоянии анализа,
выбирает инструмент, получает результат и принимает решение о следующем шаге.</p>

<h3>Двухшаговая генерация гипотез</h3>
<p>Для снижения риска галлюцинаций LLM используется двухшаговый подход:</p>
<ul>
<li><strong>Шаг 1 (статистика):</strong> алгоритм candidate mining автоматически находит значимые паттерны в данных
(сильные корреляции, межгрупповые различия, interaction effects) без участия LLM.</li>
<li><strong>Шаг 2 (LLM):</strong> модель вербализует найденные паттерны в содержательные, нетривиальные гипотезы.
LLM не придумывает паттерны — она объясняет те, что уже подтверждены данными.</li>
</ul>

<h3>Статистические тесты</h3>
<table>
<tr><th>Тест</th><th>Применяется когда</th><th>Размер эффекта</th></tr>
<tr><td>Mann-Whitney U</td><td>Сравнение двух групп (непараметрический)</td><td>rank-biserial r</td></tr>
<tr><td>Kruskal-Wallis H</td><td>Сравнение 3+ групп</td><td>eta-squared (η²)</td></tr>
<tr><td>Chi-square (χ²)</td><td>Две категориальные переменные</td><td>Cramér's V</td></tr>
<tr><td>Spearman correlation</td><td>Связь двух числовых переменных</td><td>rho (ρ)</td></tr>
<tr><td>t-test (Welch)</td><td>Сравнение средних двух групп</td><td>Cohen's d</td></tr>
</table>
<p>Все тесты сопровождаются 95% доверительными интервалами (bootstrap или аналитические).
Для контроля ложноположительных результатов при множественных сравнениях применяется
<strong>FDR-коррекция Бенджамини-Хохберга</strong>.</p>

<h3>Ограничения</h3>
<ul>
<li>Данные являются результатом опроса — возможны систематические искажения (social desirability bias).</li>
<li>Корреляция не означает причинно-следственную связь.</li>
<li>Кластеризация зависит от метода (KMeans) и метрики (Silhouette) — другие методы могут дать иные группы.</li>
<li>Качество интерпретаций зависит от возможностей LLM-модели.</li>
</ul>
</div>

<footer style="text-align: center; color: #999; margin-top: 40px; padding: 20px;">
    <p>Отчёт сгенерирован с использованием LLM-агента ({llm_backend or "LLM"}) + Python (pandas, scipy, sklearn)</p>
</footer>

</body>
</html>"""
    
    output_path = os.path.join(output_dir, 'report.html')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)

    return output_path
