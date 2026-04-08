#!/usr/bin/env python3
"""Generate a realistic test dataset: survey about trust in social institutions."""

import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

N = 5000

# --- Demographics ---
age = np.random.normal(45, 15, N).clip(18, 85).astype(int)

gender_probs = [0.46, 0.54]
gender = np.random.choice(['Мужской', 'Женский'], N, p=gender_probs)

education_levels = [
    'Неполное среднее', 'Среднее общее', 'Среднее специальное',
    'Незаконченное высшее', 'Высшее', 'Два и более высших / учёная степень'
]
edu_probs_base = [0.05, 0.15, 0.30, 0.10, 0.30, 0.10]
education = np.random.choice(education_levels, N, p=edu_probs_base)

income_levels = [
    'До 20 000 руб.', '20 000 - 40 000 руб.', '40 000 - 70 000 руб.',
    '70 000 - 100 000 руб.', '100 000 - 150 000 руб.', 'Свыше 150 000 руб.',
    'Отказ от ответа'
]
income = np.random.choice(income_levels, N, p=[0.10, 0.20, 0.25, 0.20, 0.12, 0.05, 0.08])

region_types = ['Москва', 'Санкт-Петербург', 'Город-миллионник', 'Крупный город', 'Малый город', 'Село / ПГТ']
region = np.random.choice(region_types, N, p=[0.12, 0.06, 0.15, 0.22, 0.25, 0.20])

marital = np.random.choice(
    ['Женат/Замужем', 'Не женат/Не замужем', 'Разведён(а)', 'Вдовец/Вдова', 'Гражданский брак'],
    N, p=[0.45, 0.20, 0.12, 0.08, 0.15]
)

children = np.random.choice(['Нет детей', '1 ребёнок', '2 ребёнка', '3 и более'], N, p=[0.25, 0.30, 0.30, 0.15])

employment = np.random.choice(
    ['Работаю полный день', 'Работаю частично', 'Пенсионер', 'Безработный', 'Студент', 'Домохозяйка/Домохозяин', 'ИП / Самозанятый'],
    N, p=[0.40, 0.10, 0.18, 0.07, 0.08, 0.07, 0.10]
)

# --- Trust variables (1-5 scale, with patterns) ---
trust_institutions = [
    'Президент', 'Правительство РФ', 'Государственная Дума',
    'Совет Федерации', 'Губернатор / глава региона', 'Местная администрация',
    'Полиция', 'Суды', 'Прокуратура', 'Армия',
    'Церковь / религиозные организации', 'СМИ (телевидение)',
    'СМИ (интернет-издания)', 'Социальные сети как источник информации',
    'Банки', 'Крупный бизнес', 'Малый бизнес',
    'Профсоюзы', 'НКО / благотворительные организации',
    'Общественная палата', 'Уполномоченный по правам человека',
    'Система здравоохранения', 'Система образования',
    'Пенсионный фонд', 'Налоговая служба'
]

data = {
    'respondent_id': range(1, N + 1),
    'age': age,
    'gender': gender,
    'education': education,
    'income': income,
    'region_type': region,
    'marital_status': marital,
    'children': children,
    'employment': employment,
}

# Create education numeric for correlations
edu_numeric = {
    'Неполное среднее': 1, 'Среднее общее': 2, 'Среднее специальное': 3,
    'Незаконченное высшее': 4, 'Высшее': 5, 'Два и более высших / учёная степень': 6
}

edu_num = np.array([edu_numeric[e] for e in education])

for inst in trust_institutions:
    base = np.random.normal(3.0, 1.0, N)
    
    # Age patterns
    if inst in ['Церковь / религиозные организации', 'Армия', 'Президент']:
        base += (age - 45) * 0.02  # older people trust more
    if inst in ['СМИ (интернет-издания)', 'Социальные сети как источник информации']:
        base -= (age - 45) * 0.015  # younger people trust more
    
    # Education patterns
    if inst in ['СМИ (телевидение)', 'Церковь / религиозные организации']:
        base -= edu_num * 0.15  # higher edu = less trust in TV and church
    if inst in ['СМИ (интернет-издания)', 'НКО / благотворительные организации']:
        base += edu_num * 0.1
    
    # Correlated trust: police-courts-prosecution
    if inst == 'Суды':
        if 'trust_Полиция' in data:
            base = data['trust_Полиция'] + np.random.normal(0, 0.5, N)
    if inst == 'Прокуратура':
        if 'trust_Полиция' in data:
            base = data['trust_Полиция'] + np.random.normal(0.1, 0.4, N)
    
    # Correlated trust: government block
    if inst == 'Государственная Дума':
        if 'trust_Правительство РФ' in data:
            base = data['trust_Правительство РФ'] + np.random.normal(-0.2, 0.5, N)
    
    # Income effect on bank trust
    if inst == 'Банки':
        income_num = {'До 20 000 руб.': 1, '20 000 - 40 000 руб.': 2, '40 000 - 70 000 руб.': 3,
                      '70 000 - 100 000 руб.': 4, '100 000 - 150 000 руб.': 5, 'Свыше 150 000 руб.': 6, 'Отказ от ответа': 3}
        inc_num = np.array([income_num[i] for i in income])
        base += inc_num * 0.1
    
    # Region effect
    if inst in ['Местная администрация', 'Губернатор / глава региона']:
        region_effect = {'Москва': 0.3, 'Санкт-Петербург': 0.2, 'Город-миллионник': 0,
                        'Крупный город': -0.1, 'Малый город': -0.2, 'Село / ПГТ': -0.3}
        base += np.array([region_effect[r] for r in region])
    
    base = np.clip(np.round(base), 1, 5).astype(int)
    data[f'trust_{inst}'] = base

# --- Additional opinion questions ---
life_satisfaction = np.clip(np.round(np.random.normal(3.2, 1.1, N)), 1, 5).astype(int)
data['life_satisfaction'] = life_satisfaction

economic_situation = np.random.choice(
    ['Значительно улучшилось', 'Немного улучшилось', 'Не изменилось', 'Немного ухудшилось', 'Значительно ухудшилось'],
    N, p=[0.05, 0.15, 0.40, 0.25, 0.15]
)
data['economic_situation_change'] = economic_situation

country_direction = np.random.choice(
    ['В правильном направлении', 'В неправильном направлении', 'Затрудняюсь ответить'],
    N, p=[0.40, 0.30, 0.30]
)
data['country_direction'] = country_direction

# News sources (multiple choice as separate columns)
news_sources = ['TV', 'Radio', 'Newspapers', 'Internet_news', 'Social_media', 'Telegram', 'Friends_family', 'Dont_follow']
for src in news_sources:
    prob = {'TV': 0.60, 'Radio': 0.20, 'Newspapers': 0.10, 'Internet_news': 0.55,
            'Social_media': 0.45, 'Telegram': 0.40, 'Friends_family': 0.30, 'Dont_follow': 0.05}
    data[f'news_source_{src}'] = np.random.choice([0, 1], N, p=[1-prob[src], prob[src]])

# Political interest
data['political_interest'] = np.random.choice(
    ['Очень интересуюсь', 'Скорее интересуюсь', 'Скорее не интересуюсь', 'Совсем не интересуюсь'],
    N, p=[0.10, 0.30, 0.35, 0.25]
)

# Voting
data['voted_last_election'] = np.random.choice(
    ['Да', 'Нет', 'Не помню', 'Отказ от ответа'],
    N, p=[0.55, 0.30, 0.05, 0.10]
)

# Internet usage
data['internet_hours_daily'] = np.clip(np.round(np.random.exponential(3, N), 1), 0, 16)

# Social media usage
data['social_media_usage'] = np.random.choice(
    ['Несколько раз в день', 'Раз в день', 'Несколько раз в неделю', 'Реже', 'Не пользуюсь'],
    N, p=[0.35, 0.20, 0.15, 0.15, 0.15]
)

# Personal experience with institutions
for inst_short in ['police', 'courts', 'healthcare', 'education']:
    data[f'personal_experience_{inst_short}'] = np.random.choice(
        ['Положительный', 'Скорее положительный', 'Нейтральный', 'Скорее отрицательный', 'Отрицательный', 'Не было опыта'],
        N, p=[0.08, 0.15, 0.20, 0.15, 0.10, 0.32]
    )

# Corruption perception
data['corruption_level'] = np.random.choice(
    ['Очень высокий', 'Высокий', 'Средний', 'Низкий', 'Очень низкий', 'Затрудняюсь ответить'],
    N, p=[0.15, 0.25, 0.30, 0.12, 0.03, 0.15]
)

# Freedom of speech
data['freedom_of_speech'] = np.random.choice(
    ['Полностью свободна', 'Скорее свободна', 'Скорее не свободна', 'Совсем не свободна', 'Затрудняюсь ответить'],
    N, p=[0.10, 0.25, 0.30, 0.15, 0.20]
)

# Safety feeling
data['safety_feeling'] = np.clip(np.round(np.random.normal(3.5, 1.0, N)), 1, 5).astype(int)

# Future optimism
data['future_optimism'] = np.random.choice(
    ['Оптимистично', 'Скорее оптимистично', 'Нейтрально', 'Скорее пессимистично', 'Пессимистично'],
    N, p=[0.10, 0.25, 0.30, 0.20, 0.15]
)

# --- Add some messiness (as they expect) ---
df = pd.DataFrame(data)

# Convert trust columns to object type first (to allow mixed values)
trust_cols = [c for c in df.columns if 'trust_' in c]
for col in trust_cols:
    df[col] = df[col].astype(object)
df['age'] = df['age'].astype(object)
df['internet_hours_daily'] = df['internet_hours_daily'].astype(object)

# Random NaN (about 3% of data)
for col in df.columns:
    if col != 'respondent_id':
        nan_mask = np.random.random(N) < 0.03
        df.loc[nan_mask, col] = np.nan

# Some weird values in trust columns
for i in np.random.choice(N, 50):
    col = np.random.choice(trust_cols)
    df.at[i, col] = np.random.choice(['', 'н/д', 'отказ', '-', '99'])

# Mixed types in age
for i in np.random.choice(N, 20):
    df.at[i, 'age'] = np.random.choice(['двадцать', 'тридцать', '', 'N/A'])

# Mixed types in internet hours
for i in np.random.choice(N, 15):
    df.at[i, 'internet_hours_daily'] = np.random.choice(['много', 'мало', '', 'не знаю'])

print(f"Dataset shape: {df.shape}")
print(f"Columns: {len(df.columns)}")
df.to_csv('/home/claude/survey-analyzer/data/survey_trust.csv', index=False, encoding='utf-8-sig')
print("Saved to data/survey_trust.csv")
