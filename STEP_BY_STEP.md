# Пошаговая инструкция: Запуск проекта

## Шаг 0. Подготовка

Убедись что установлено:
- Python 3.10+ (`python --version`)
- Git (`git --version`)
- GPU с >=12 GB VRAM (для Nemotron-Nano-12B, Q8_0)

---

## Шаг 1. Установка зависимостей

```bash
cd survey-analyzer

python -m venv venv
source venv/bin/activate   # Linux/Mac
# venv\Scripts\activate    # Windows

pip install -r requirements.txt
```

---

## Шаг 2. Настройка LLM

### Вариант A — llama.cpp + Nemotron (рекомендуется)

```bash
# Запустить llama-server (скрипт уже настроен)
./start_nemotron_server.sh

# Проверить что сервер отвечает
curl http://127.0.0.1:8000/v1/models
```

Настройки в `.env`:
```
LLM_BACKEND=llama_cpp
LLAMA_CPP_URL=http://127.0.0.1:8000
LLAMA_CPP_MODEL=nemotron-nano-12b
```

### Вариант B — GigaChat API (Сбер)

```
LLM_BACKEND=gigachat
GIGACHAT_API_KEY=ваш_ключ_с_developers.sber.ru
GIGACHAT_MODEL=GigaChat
```

---

## Шаг 3. Запуск анализа

```bash
# ReAct-агент (основной режим)
python main.py data/survey_trust.csv

# Фиксированный pipeline (для отладки)
python main.py data/survey_trust.csv --fallback
```

В терминале появится пошаговый лог решений агента:
```
============================================================
  SURVEY AUTO-ANALYZER (ReAct Agent)
============================================================

── Шаг 1 ──
  Мысль: Загружаю данные для анализа...
  Инструмент: load_data
  Результат: Загружено: 1600 строк × 21 столбцов.
...

✅ ГОТОВО! Отчёт: output/report.html
   PDF: output/report.pdf
```

---

## Шаг 4. Результаты

Отчёт: `output/report.html` (открой в браузере) и `output/report.pdf`.

Содержит:
1. Описание данных
2. Анализ структуры (агент)
3. Распределения доверия + графики
4. Корреляции + heatmap
5. Демография vs доверие
6. Кластеры (KMeans + PCA + radar)
7. Проверка гипотез (тесты + CI + эффекты)
8. Итоговое резюме
9. Методология

---

## Шаг 5. Отладка

### llama-server не отвечает
```bash
curl http://127.0.0.1:8000/v1/models
# Если ошибка — перезапусти:
./start_nemotron_server.sh
```

### LLM возвращает невалидный JSON
Агент автоматически переключится на fallback pipeline после 3 ошибок парсинга подряд. Pipeline не упадёт.

### Ошибка в конкретном столбце
Смотри `output/agent_history.json` — там сохранена вся история решений агента.

---

## Шаг 6. Финальный чеклист

- [ ] `python main.py data/ФАЙЛ.csv` — отработал без ошибок
- [ ] `output/report.html` — графики на месте, гипотезы осмысленные
- [ ] PDF-версия готова
- [ ] В `.env` нет захардкоженных ключей
- [ ] Прочитал `PROJECT_GUIDE.md` — можешь объяснить каждый этап
