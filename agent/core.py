"""
Ядро агента — LLM-оркестратор пайплайна анализа.
Агент сам решает, какие инструменты вызвать и в каком порядке.
Поддерживает бэкенды: llama.cpp (Nemotron) и GigaChat (Сбер).
"""

import json
import os
import re
import sys
import requests
from config import (
    LLM_BACKEND, GIGACHAT_CREDENTIALS, GIGACHAT_SCOPE, GIGACHAT_MODEL,
    LLAMA_CPP_MODEL, LLAMA_CPP_URL,
    LLM_TEMPERATURE, LLM_MAX_TOKENS
)


def create_llm():
    """Создаёт экземпляр LLM в зависимости от выбранного бэкенда."""
    if LLM_BACKEND == "gigachat":
        from langchain_gigachat import GigaChat
        return GigaChat(
            credentials=GIGACHAT_CREDENTIALS,
            scope=GIGACHAT_SCOPE,
            model=GIGACHAT_MODEL,
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            verify_ssl_certs=False,
        )
    elif LLM_BACKEND == "llama_cpp":
        return {"type": "llama_cpp"}  # llama.cpp server через OpenAI-compatible API
    else:
        raise ValueError(f"Неизвестный бэкенд: {LLM_BACKEND}")


def _sanitize_llm_response(text: str) -> str:
    """Убирает из ответа LLM теги <think>...</think> и chain-of-thought преамбулы."""
    if not text:
        return text
    # Удаляем блоки <think>...</think> (multiline)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Удаляем незакрытый <think> в начале
    text = re.sub(r"^<think>.*", "", text, flags=re.DOTALL | re.MULTILINE)
    # Удаляем оставшиеся теги </think>
    text = text.replace("</think>", "")
    return text.strip()


def ask_llm(llm, prompt: str) -> str:
    """Отправляет запрос к LLM и возвращает ответ."""
    try:
        if isinstance(llm, dict) and llm.get("type") == "llama_cpp":
            raw = _ask_llama_cpp(prompt)
        else:
            response = llm.invoke(prompt)
            raw = response.content
        return _sanitize_llm_response(raw)
    except Exception as e:
        print(f"[LLM ERROR] {e}")
        return f"Ошибка LLM: {e}"


def _ask_llama_cpp(prompt: str) -> str:
    """Запрос к локальной GGUF-модели через llama-server."""
    payload = {
        "model": LLAMA_CPP_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": LLM_TEMPERATURE,
        "max_tokens": LLM_MAX_TOKENS,
        "stream": False,
    }
    try:
        response = requests.post(
            f"{LLAMA_CPP_URL.rstrip('/')}/v1/chat/completions",
            json=payload,
            timeout=300,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]
    except requests.exceptions.ConnectionError:
        print("[ERROR] llama-server не запущен. Запусти: ./start_nemotron_server.sh")
        return "Ошибка: llama-server не доступен"
    except Exception as e:
        print(f"[LLAMA_CPP ERROR] {e}")
        return f"Ошибка llama.cpp: {e}"


def agent_analyze_structure(llm, data_description: str) -> str:
    """Агент анализирует структуру данных и планирует анализ."""
    prompt = f"""Ты — аналитик данных. Тебе дано описание социологического датасета.

Описание данных:
{data_description}

Задача:
1. Определи, какие переменные относятся к доверию институтам, какие — демографические, какие — дополнительные.
2. Предложи план разведочного анализа: что проверить в первую очередь, какие связи могут быть интересны.
3. Укажи, какие потенциальные проблемы с данными ты видишь.

Ответь структурированно."""
    
    return ask_llm(llm, prompt)


def agent_generate_hypotheses(llm, eda_results: str, cluster_info: str) -> str:
    """Агент генерирует содержательные гипотезы на основе EDA."""
    prompt = f"""Ты — социолог-аналитик. На основе результатов разведочного анализа
сформулируй 5-6 содержательных, нетривиальных гипотез.

Результаты анализа:
{eda_results}

Информация о кластерах:
{cluster_info}

Требования к гипотезам:
- Каждая гипотеза ДОЛЖНА быть содержательной и нетривиальной. НЕ пиши банальности вроде "мужчины и женщины отличаются".
- Примеры ХОРОШИХ гипотез:
  * "Доверие к полиции и судам ходят вместе — кто не доверяет одному, не доверяет и другому" (единый фактор силовых институтов)
  * "Выделяется кластер тотальных скептиков — не доверяют ничему, и у них общий соцдем-профиль"
  * "Возраст — главный предиктор доверия к церкви, сильнее пола и образования"
  * "Эффект образования на доверие к СМИ сильнее у молодых, чем у пожилых" (interaction effect)
- Гипотезы должны быть проверяемы статистически
- Для каждой гипотезы укажи: какой тест нужен и какие переменные сравнивать
- Используй только реальные названия столбцов из данных, не выдумывай производные поля вроде top_trust
- Если сравниваешь группы, используй точные значения категорий из данных, без переименований и без смены регистра
- Для chi_square передавай именно col1 и col2; для correlation — col1 и col2; для kruskal_wallis — value_col и group_col

Формат ответа — JSON-список:
[
  {{
    "id": 1,
    "hypothesis": "Текст гипотезы",
    "reasoning": "Почему это интересно",
    "test_type": "t_test | mann_whitney | chi_square | correlation | kruskal_wallis",
    "params": {{
      "column": "имя_столбца",
      "group_col": "имя_группирующего_столбца",
      "group1": "значение1",
      "group2": "значение2"
    }}
  }}
]

Верни ТОЛЬКО JSON, без пояснений."""
    
    return ask_llm(llm, prompt)


def agent_interpret_results(llm, hypothesis: str, test_result: str) -> str:
    """Агент интерпретирует результаты статистического теста."""
    prompt = f"""Ты — социолог. Интерпретируй результат статистического теста
для аудитории без технического образования.

Гипотеза: {hypothesis}

Результат теста:
{test_result}

Напиши:
1. Подтвердилась гипотеза или нет (и насколько уверенно)
2. Что это означает простым языком
3. Насколько силён эффект (практическая значимость)

Ответь кратко, 3-5 предложений."""
    
    return ask_llm(llm, prompt)


def agent_write_summary(llm, all_results: str) -> str:
    """Агент пишет итоговое резюме исследования."""
    prompt = f"""Ты — главный аналитик. Напиши итоговое резюме исследования доверия населения
к социальным институтам.

Все результаты:
{all_results}

Структура:
1. Главные находки (3-4 ключевых вывода)
2. Портрет кластеров: кто эти люди и чем отличаются
3. Что удивило / что не подтвердилось
4. Рекомендации для дальнейшего исследования

Пиши для аудитории без знания статистики, но с содержательными выводами.
Используй HTML-форматирование (h2, h3, p, ul, li, strong)."""
    
    return ask_llm(llm, prompt)


def parse_hypotheses_json(raw_response: str) -> list:
    """Извлекает JSON из ответа LLM (с обработкой ошибок)."""
    # Убираем markdown-обёртку если есть
    text = raw_response.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
    
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Пробуем найти JSON в тексте
        start = text.find("[")
        end = text.rfind("]") + 1
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end])
            except json.JSONDecodeError:
                pass
    
    print("[WARNING] Не удалось распарсить JSON из ответа LLM, используем fallback-гипотезы")
    return get_fallback_hypotheses()


def get_fallback_hypotheses():
    """Запасные гипотезы на случай если LLM не вернёт валидный JSON."""
    return [
        {
            "id": 1,
            "hypothesis": "Люди с высшим образованием доверяют СМИ (телевидению) меньше, чем без высшего",
            "reasoning": "Образование может развивать критическое мышление",
            "test_type": "mann_whitney",
            "params": {
                "column": "trust_СМИ (телевидение)",
                "group_col": "education",
                "group1": "Высшее",
                "group2": "Среднее общее"
            }
        },
        {
            "id": 2,
            "hypothesis": "Доверие к полиции и судам сильно коррелирует — это единый фактор доверия к правоохранительной системе",
            "reasoning": "Полиция и суды — части одной системы в восприятии граждан",
            "test_type": "correlation",
            "params": {
                "col1": "trust_Полиция",
                "col2": "trust_Суды"
            }
        },
        {
            "id": 3,
            "hypothesis": "Возраст — главный предиктор доверия к Церкви: старшее поколение доверяет значительно больше",
            "reasoning": "Религиозность традиционно выше у старшего поколения",
            "test_type": "kruskal_wallis",
            "params": {
                "value_col": "trust_Церковь / религиозные организации",
                "group_col": "age_group"
            }
        },
        {
            "id": 4,
            "hypothesis": "Молодёжь (18-30) доверяет интернет-СМИ значимо больше, чем поколение 60+",
            "reasoning": "Молодёжь выросла в цифровой среде",
            "test_type": "mann_whitney",
            "params": {
                "column": "trust_СМИ (интернет-издания)",
                "group_col": "age_group",
                "group1": "18-30",
                "group2": "60+"
            }
        },
        {
            "id": 5,
            "hypothesis": "Существует кластер 'тотальных скептиков' — людей с низким доверием ко всем институтам одновременно",
            "reasoning": "Паттерн генерализованного недоверия может выделяться в отдельный профиль",
            "test_type": "kruskal_wallis",
            "params": {
                "value_col": "trust_Президент",
                "group_col": "cluster"
            }
        },
        {
            "id": 6,
            "hypothesis": "Жители Москвы и Санкт-Петербурга доверяют местной администрации выше, чем жители малых городов и сёл",
            "reasoning": "Качество муниципального управления может отличаться",
            "test_type": "kruskal_wallis",
            "params": {
                "value_col": "trust_Местная администрация",
                "group_col": "region_type"
            }
        }
    ]
