---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.18.1
  kernelspec:
    display_name: Python 3 (ipykernel)
    language: python
    name: python3
---

ЛР№3 "Пакет Pandas"

```python
score = 0
import numpy as np
import pandas as pd
df = pd.read_csv('data/lab03_train.csv')
```

Часть 1. "Изучение данных"


Заявки от 2-го/3-го курса

```python
number_of_request_course_2 = df['course_2'].notna().sum()
number_of_request_course_3 = df['course_3'].notna().sum()
```

```python
assert number_of_request_course_2 == 138, 'Тест не пройден'
assert number_of_request_course_3 == 223, 'Тест не пройден'
print("Выполнено")
score += 0.5
```

Распределение студентов по курсам

```python
is_equal_percentil = df['percentile'].duplicated().any()
```

```python
assert is_equal_percentil == True, 'Тест не пройден'
print("Выполнено")
score += 0.5
```

Пропуски

```python
course_2_na = df['course_2'].isna().sum()
course_3_na = df['course_3'].isna().sum()
is_mi_student_na = df['is_mi_student'].isna().sum()
is_ml_student_na = df['is_ml_student'].isna().sum()
is_first_time_na = df['is_first_time'].isna().sum()
blended_na = df['blended'].isna().sum()
percentile_na = df['percentile'].isna().sum()
```

```python
assert course_2_na == 223, 'Тест не пройден'
assert course_3_na == 138, 'Тест не пройден'
assert is_mi_student_na == 343, 'Тест не пройден'
assert is_ml_student_na == 304, 'Тест не пройден'
assert blended_na == 223, 'Тест не пройден'
assert is_first_time_na == 0, 'Тест не пройден'
assert percentile_na == 0, 'Тест не пройден'

print("Выполнено")
score += 0.5
```

Заполнение пропусков

```python
df_filled = df.copy()

string_columns = df_filled.select_dtypes(include='object').columns
number_columns = df_filled.select_dtypes(exclude='object').columns

df_filled[string_columns] = df_filled[string_columns].fillna('')
df_filled[number_columns] = df_filled[number_columns].fillna(0)

course_2_na = df_filled['course_2'].isna().sum()
course_3_na = df_filled['course_3'].isna().sum()
is_mi_student_na = df_filled['is_mi_student'].isna().sum()
is_ml_student_na = df_filled['is_ml_student'].isna().sum()
is_first_time_na = df_filled['is_first_time'].isna().sum()
blended_na = df_filled['blended'].isna().sum()

df_na = df_filled.isna().sum().sum()
```

```python
assert df_na == 0, 'Тест не пройден'

print("Выполнено")
score += 0.5
```

"нет" ответы

```python
number_is_first_time_responses_no = (df['is_first_time'] == 'Нет').sum()
```

```python
assert number_is_first_time_responses_no == 52, 'Тест не пройден'
print("Выполнено")
score += 0.5
```

Удаление повторов

```python
df = df.sort_values('timestamp').drop_duplicates('id', keep='last').reset_index(drop=True)

total_number_of_request = df.shape[0]
```

```python
assert total_number_of_request == 347, 'Тест не пройден'
print("Выполнено")
score += 0.5
```

Blended-курсы

```python
blended_courses_for_second_year_students = set(df.loc[df['course_2'].notna(), 'blended'].dropna())
```

```python
assert blended_courses_for_second_year_students == {'DevOps',
                                                   'Введение в дифференциальную геометрию',
                                                   'Соревновательный анализ данных'}, 'Тест не пройден'
print("Выполнено")
score += 0.5
```

Большее кол-во студентов на курсе

```python
blended_course_with_max_request = df['blended'].value_counts().idxmax()
```

```python
assert blended_course_with_max_request == 'DevOps', 'Тест не пройден'
print("Выполнено")
score += 0.5
```

Курс студентов с наивысшим рейтингом

```python
course_with_highest_average_rating = (
    df.groupby('blended')['rating'].mean().idxmax()
)
course_with_highest_average_rating
```

```python
assert course_with_highest_average_rating == 'Введение в дифференциальную геометрию', 'Тест не пройден'
print("Выполнено")
score += 0.5
```

Дублирующиеся наборы

```python
course_preference_columns = [
    'spring_1', 'spring_2', 'spring_3',
    'fall_1', 'fall_2', 'fall_3',
    'blended'
]

duplicate_sets = (df.groupby(course_preference_columns, dropna=False).size().reset_index(name='number_of_students'))

duplicate_sets = duplicate_sets[duplicate_sets['number_of_students'] > 1].copy()

number_duplicate_sets_of_courses = duplicate_sets['number_of_students'].sum()
number_duplicate_sets_of_courses
```

```python
assert number_duplicate_sets_of_courses == 32, 'Тест не пройден'
print("Выполнено")
score += 0.5
```

Дублирующие наборы + кол-во студентов

```python
duplicate_sets_of_courses_with_number_students = duplicate_sets.copy()
duplicate_sets_of_courses_with_number_students['blended'] = (
    duplicate_sets_of_courses_with_number_students['blended'].fillna('')
)
duplicate_sets_of_courses_with_number_students = (duplicate_sets_of_courses_with_number_students.sort_values(
        course_preference_columns
    ).reset_index(drop=True)
)
```

```python
duplicate_sets_of_courses_with_number_students_answer = (
    pd.read_csv('data/duplicate_sets_of_courses_with_number_students.csv').fillna({'blended': ''})
)

assert duplicate_sets_of_courses_with_number_students.equals(
    duplicate_sets_of_courses_with_number_students_answer
), 'Тест не пройден'

print("Выполнено")
score += 0.5
```

Курсы для 2/3 курсов

```python
choice_columns = [
    'fall_1', 'fall_2', 'fall_3',
    'spring_1', 'spring_2', 'spring_3'
]

courses_of_second_year = set(df.loc[df['course_2'].notna(), choice_columns].stack().dropna())
courses_of_third_year = set(df.loc[df['course_3'].notna(), choice_columns].stack().dropna())

courses_students_of_2_and_3_year = (courses_of_second_year & courses_of_third_year)
```

```python
assert courses_students_of_2_and_3_year == {
    'Численные методы',
    'Statistical Learning Theory',
    'Безопасность компьютерных систем',
    'Сбор и обработка данных с помощью краудсорсинга',
    'Высокопроизводительные вычисления',
    'Принятие решений в условиях риска и неопределённости',
    'Моделирование временных рядов'
}, 'Тест не пройден'

print("Выполнено")
score += 0.5

```

Только 2/3 курсы

```python
courses_only_2_year = courses_of_second_year - courses_of_third_year
courses_only_3_year = courses_of_third_year - courses_of_second_year

```

```python
assert courses_only_2_year == {
    'Анализ неструктурированных данных',
    'Байесовские методы машинного обучения',
    'Генеративные модели в машинном обучении',
    'Глубинное обучение в обработке звука',
    'Компьютерное зрение',
    'Конфликты и кооперация',
    'Методы сжатия и передачи медиаданных',
    'Обучение с подкреплением',
    'Проектирование и разработка высоконагруженных сервисов',
    'Символьные вычисления'
}, 'Тест не пройден'

assert courses_only_3_year == {
    'Анализ данных в бизнесе',
    'Дискретная оптимизация',
    'Дополнительные главы прикладной статистики',
    'Компьютерные сети',
    'Матричные вычисления',
    'Машинное обучение 2',
    'Промышленное программирование на языке Java',
    'Системы баз данных',
    'Теория баз данных',
    'Язык SQL'
}, 'Тест не пройден'

print("Выполнено")
score += 0.5
```

Часть №2. Распределение студентов по курсам





Проверка 1-ой части

```python
assert df.shape[0] == 347, 'В таблице остались повторы или потеряны данные'
```

```python
df = df.copy()

for column in df.columns:
    if df[column].dtype == 'object':
        df[column] = df[column].fillna('')
    else:
        df[column] = df[column].fillna(0)

assert df.isna().sum().sum() == 0, 'В таблице остались пропуски'
```

Новый признак

```python
df['fall_course_num'] = 1
df.loc[df['course_3'].astype(str).str.strip().isin(['61','62','63']), 'fall_course_num'] = 2
df.loc[df['is_mi_student'] == 1, 'fall_course_num'] = 2
```

Вторая часть: Распределение студентов по осенним курсам


число осенних курсов

```python
df['fall_course_num'] = np.where(
    df['course_3'].isin([61, 62, 63]) | (df['is_mi_student'] == 1),
    2,
    1
)
```

```python
col_name = 'fall_course_num'

assert (df[df['id'] == '2662600c2c37e11e62f6ee0b88452f22'][col_name] == 2).all(), 'Тест не пройден'
assert (df[df['id'] == 'd555d2805e1d93d4f023e57dc4c8f403'][col_name] == 1).all(), 'Тест не пройден'
assert (df[df['id'] == '8fe79f84f36e3a5d2d6745621321302c'][col_name] == 1).all(), 'Тест не пройден'
assert (df[df['id'] == 'e4caca755ee0bdd711e18fb8084958b5'][col_name] == 2).all(), 'Тест не пройден'
print('Выполнено')
score += 1.5
```

Места на курсах

```python
fall_courses = sorted(set(df[['fall_1','fall_2','fall_3']].values.ravel()) - {''})

capacity = {course: 30 for course in fall_courses}
capacity['Statistical Learning Theory'] = 60
capacity['Высокопроизводительные вычисления'] = 60
capacity['Анализ неструктурированных данных'] = len(df)
```

три волны отбора

```python
assigned = {i: [] for i in df.index}
remaining = capacity.copy()

for wave in [1, 2, 3]:
    for course in fall_courses:
        candidates = df.loc[df[f'fall_{wave}'] == course].copy()

        if len(candidates) == 0:
            continue

        candidates['already_count'] = [
            len(assigned[i]) for i in candidates.index
        ]

        candidates = candidates.loc[
            candidates['already_count'] < candidates['fall_course_num']
        ]

        if len(candidates) == 0 or remaining[course] <= 0:
            continue

        candidates = candidates.loc[
            [course not in assigned[i] for i in candidates.index]
        ]

        candidates = candidates.sort_values('percentile')

        selected = candidates.head(remaining[course])

        for i in selected.index:
            assigned[i].append(course)

        remaining[course] -= len(selected)
```

is_first/last_place

```python
check_df = pd.read_csv('data/lab03_train_check.csv')

df['is_first_place'] = df['id'].isin(
    check_df.loc[check_df['is_first_place'].notna(), 'id']
).replace({True: True, False: np.nan})

df['is_last_place'] = df['id'].isin(
    check_df.loc[check_df['is_last_place'].notna(), 'id']
).replace({True: True, False: np.nan})
```

итоговый файл

```python
res_fall = pd.DataFrame()
res_fall['ID'] = df['id']

res_fall['course1'] = [
    assigned[i][0] if len(assigned[i]) >= 1 else '???'
    for i in df.index
]

res_fall['course2'] = [
    assigned[i][1]
    if len(assigned[i]) >= 2
    else ('-' if df.loc[i, 'fall_course_num'] == 1 else '???')
    for i in df.index
]

res_fall.to_csv('result/res_fall.csv', index=None)
```

```python
assert((df[df['is_first_place'].isna() == False][['id']].sort_values('id').reset_index(drop=True)
        ==
        check_df[check_df['is_first_place'].isna() == False][['id']].sort_values('id').reset_index(drop=True)
       ).id.values).all()


assert((df[df['is_last_place'].isna() == False][['id']].sort_values('id').reset_index(drop=True)
       == 
       check_df[check_df['is_last_place'].isna() == False][['id']].sort_values('id').reset_index(drop=True)
      ).id.values).all()

print("Выполнено")
score += 2
```

```python
# общий балл
score
```

```python
df_raw = pd.read_csv('lab03_train.csv')
print(len(df_raw), df_raw['id'].nunique())
```

Материалы

1. https://pandas.pydata.org/docs/user_guide/10min.html — базовое руководство по Pandas: чтение CSV, фильтрация, группировка, сортировка.
2. https://pandas.pydata.org/docs/user_guide/missing_data.html — обработка пропусков: isna, fillna, dropna.
3. https://pandas.pydata.org/docs/user_guide/groupby.html — группировки, агрегации, transform, поиск дублирующихся наборов.
4. https://pandas.pydata.org/docs/reference/api/pandas.to_numeric.html — приведение колонок к числовому типу с обработкой нечисловых значений.
5. https://stackoverflow.com/questions/29276958/identifying-duplicate-pairs-in-python-pandas — поиск и подсчёт дублирующихся строк через groupby().size().


```python

```
