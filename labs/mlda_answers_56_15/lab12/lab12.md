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

ЛР№12 "Предсказание пола клиента по транзакциям"


Описание данных


__transactions.csv__ - таблица содержит историю транзакций клиентов банка за один год и три месяца.
* customer_id - идентификатор клиента
* tr_datetime - день и время совершения транзакции (дни нумеруются с начала данных)
* mcc_code - mcc-код транзакции
* tr_type - тип транзакции
* amount - сумма транзакции в условных единицах; со знаком "+" — начисление средств клиенту (приходная транзакция), "-" — списание средств (расходная транзакция)
* term_id - идентификатор терминала

__gender_train.csv__ - таблица содержит информацию по полу для части клиентов, для которых он известен.
* customer_id - идентификатор клиента
* gender - пол клиента
* gender_test_kaggle_sample_submission.csv - пример файла для загрузки решения на Kaggle. Структура таблицы аналогична gender_train.csv

__tr_mcc_codes.csv__ - таблица содержит описание mcc-кодов транзакций.
* mcc_code - mcc-код транзакции
* mcc_description - описание mcc-кода транзакции

__tr_types.csv__ - таблица содержит описание типов транзакций.
* tr_type - тип транзакции
* tr_description - описание типа транзакции

__gender_pred_sample.csv__ - пример файла решения.
* customer_id - идентификатор клиента
* probability - вероятность принадлежности к полу "1"

```python
from warnings import filterwarnings

import pandas as pd
import numpy as np

import xgboost as xgb
import re
import matplotlib.pyplot as plt

filterwarnings('ignore')
```

Подготовка данных

```python
# Считываем данные
tr_mcc_codes = pd.read_csv('./data/tr_mcc_codes.csv', sep=';', index_col='mcc_code')
tr_types = pd.read_csv('./data/tr_types.csv', sep=';', index_col='tr_type')

transactions = pd.read_csv('./data/transactions.csv', index_col='customer_id')
transactions.describe()
```

```python
gender_train = pd.read_csv('./data/gender_train.csv', index_col='customer_id')
gender_test = pd.DataFrame(columns=['gender'], index = list(set(transactions.index) - set(gender_train.index)))
# gender_test = pd.read_csv('./data/gender_test_kaggle_sample_submission.csv', index_col='customer_id')

transactions_train = transactions.join(gender_train, how='inner')
transactions_test = transactions.join(gender_test, how='inner')
```

```python
print(f'Всего уникальных клиентов: {transactions.index.nunique()}')
print(f'Всего уникальных клиентов с известным полом (train): {transactions_train.index.nunique()}')
print(f'Всего уникальных клиентов с неизвестным полом (test): {transactions_test.index.nunique()}')
```

Формирование признаков

```python
# Добавим дополнительные признаки по каждому пользователю в модель.
# Для этого будем анализировать дни недели, часы и состояние дня/ночи.
for df in [transactions_train, transactions_test]:
    df['weekday'] = df['tr_datetime'].str.split().apply(lambda x: int(x[0]) % 7)
    df['hour'] = df['tr_datetime'].apply(lambda x: re.search(' \d*', x).group(0)).astype(int)
    df['isday'] = df['hour'].between(6, 22).astype(int)

transactions_train.sample
```

```python
def add_time_features(df):
    df = df.copy()
    time_parts = df['tr_datetime'].str.extract(r'^(\d+)\s+(\d{1,2}):(\d{2}):(\d{2})')
    df['day'] = time_parts[0].astype(int)
    df['hour'] = time_parts[1].astype(int)
    df['weekday'] = df['day'] % 7
    df['isday'] = df['hour'].between(6, 22).astype(int)
    return df

transactions_train = add_time_features(transactions_train)
transactions_test = add_time_features(transactions_test)
```

```python
def features_creation(x): 
    '''Формирование признаков по каждому пользователю'''
    
    features = []

    # ВременнЫе признаки
    features.append(pd.Series(x['weekday'].value_counts(normalize=True).add_prefix('weekday_')))
    features.append(pd.Series(x['hour'].value_counts(normalize=True).add_prefix('hour_')))
    features.append(pd.Series(x['isday'].value_counts(normalize=True).add_prefix('isday_')))
    
    # Стандартные агрегации, посчитанные на расходах и приходах клиента: 
    # минимум, максимум, среднее, медиана, среднеквадратичное отклонение, количество
    features.append(pd.Series(x[x['amount']>0]['amount'].agg(['min', 'max', 'mean', 'median', 'std', 'count'])\
                                                        .add_prefix('positive_transactions_')))
    features.append(pd.Series(x[x['amount']<0]['amount'].agg(['min', 'max', 'mean', 'median', 'std', 'count'])\
                                                        .add_prefix('negative_transactions_')))

    # Распределение транзакций по MCC-кодам и типам операций
    features.append(x['mcc_code'].value_counts(normalize=True).add_prefix('mcc_'))
    features.append(x['tr_type'].value_counts(normalize=True).add_prefix('tr_type_'))

    # Агрегации по всем операциям
    features.append(x['amount'].agg(
        ['min', 'max', 'mean', 'median', 'std', 'count']
    ).add_prefix('amount_'))

    # Отдельные агрегации по поступлениям и списаниям
    positive = x.loc[x['amount'] > 0, 'amount']
    negative = x.loc[x['amount'] < 0, 'amount']

    features.append(positive.agg(
        ['min', 'max', 'mean', 'median', 'std', 'count']
    ).add_prefix('positive_'))

    features.append(negative.agg(
        ['min', 'max', 'mean', 'median', 'std', 'count']
    ).add_prefix('negative_'))

    return pd.concat(features)
```

```python
data_train = transactions_train.groupby(transactions_train.index).apply(features_creation).unstack(-1)
data_test = transactions_test.groupby(transactions_test.index).apply(features_creation).unstack(-1)
```

формирование одинакового набора признаков train и test

```python
data_train, data_test = data_train.align(
    data_test,
    join='outer',
    axis=1
)

data_train = data_train.fillna(0)
data_test = data_test.fillna(0)
```

Построение модели

```python
def cv_score(params, train, y_true):
    '''Cross-validation score (среднее значение метрики ROC AUC на тренировочных данных)'''
    cv_res=xgb.cv(params, xgb.DMatrix(train, y_true),
                  early_stopping_rounds=10, maximize=True, 
                  num_boost_round=10000, nfold=5, stratified=True)
    index_argmax = cv_res['test-auc-mean'].argmax()
    print(f'Cross-validation, ROC AUC: {cv_res.loc[index_argmax]['test-auc-mean']:.3f}+-{cv_res.loc[index_argmax]['test-auc-std']:.3f}')
    print(f'Trees: {index_argmax}')
```

```python
def fit_predict(params, num_trees, train, test, target):
    '''Построение модели + возврат результатов классификации тестовых пользователей'''
    params['learning_rate'] = params['eta']
    clf = xgb.train(params, xgb.DMatrix(train.values, target, feature_names=list(train.columns)), 
                    num_boost_round=num_trees, maximize=True)
    y_pred = clf.predict(xgb.DMatrix(test.values, feature_names=list(train.columns)))
    submission = pd.DataFrame(index=test.index, data=y_pred, columns=['probability'])
    return clf, submission
```

```python
def draw_feature_importances(clf, top_k=10):
    '''Отрисовка важности переменных. Важность переменной - количество разбиений выборки, 
    в которых участвует данная переменная. Чем больше - тем она, вероятно, лучше 
    '''
    plt.figure(figsize=(10, 10))
    
    importances = dict(sorted(clf.get_score().items(), key=lambda x: x[1])[-top_k:])
    y_pos = np.arange(len(importances))
    
    plt.barh(y_pos, list(importances.values()), align='center', color='green')
    plt.yticks(y_pos, importances.keys(), fontsize=12)
    plt.xticks(fontsize=12)
    plt.xlabel('Feature importance', fontsize=15)
    plt.title('Features importances, Sberbank Gender Prediction', fontsize=18)
    plt.ylim(-0.5, len(importances) - 0.5)
    plt.show()
```

```python
def draw_feature_importances(clf, top_k=10):
    '''Отрисовка важности переменных. Важность переменной - количество разбиений выборки, 
    в которых участвует данная переменная. Чем больше - тем она, вероятно, лучше 
    '''
    plt.figure(figsize=(10, 10))
    
    importances = dict(sorted(clf.get_score().items(), key=lambda x: x[1])[-top_k:])
    y_pos = np.arange(len(importances))
    
    plt.barh(y_pos, list(importances.values()), align='center', color='green')
    plt.yticks(y_pos, importances.keys(), fontsize=12)
    plt.xticks(fontsize=12)
    plt.xlabel('Feature importance', fontsize=15)
    plt.title('Features importances, Sberbank Gender Prediction', fontsize=18)
    plt.ylim(-0.5, len(importances) - 0.5)
    plt.show()
```

```python
params = {
    'eta': 0.1,
    'max_depth': 3,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'gamma': 0,
    'lambda': 1,
    'alpha': 0,
    'min_child_weight': 1,
    'eval_metric': 'auc',
    'objective': 'binary:logistic',
    'booster': 'gbtree',
    'nthread': -1,
    'tree_method': 'hist',
    'seed': 42
}


# cv_results = xgb.cv(
#     params=params,
#     dtrain=dtrain,
#     num_boost_round=2000,
#     nfold=5,
#     stratified=True,
#     early_stopping_rounds=50,
#     maximize=True,
#     metrics='auc',
#     seed=42,
#     verbose_eval=False
# )


target = gender_train.loc[data_train.index, 'gender']

dtrain = xgb.DMatrix(data_train, label=target)

# best_auc = cv_results['test-auc-mean'].iloc[-1]
# best_auc_std = cv_results['test-auc-std'].iloc[-1]
# best_iteration = len(cv_results)

cv_score(params, data_train, target)
```

```python
clf, submission = fit_predict(params, 180, data_train, data_test, target)
```

Построение решения

```python
draw_feature_importances(clf, 10)
```

```python
# В итоге можем отправить полученное решение на платформу Kaggle. 
# Для этого выгрузим его в *.csv - файл, после чего полученный файл можем загружать в качестве ответа.

## с customer_id
# dtest = xgb.DMatrix(data_test)
# test_probability = clf.predict(dtest)
# submission = pd.DataFrame({
#     'customer_id': data_test.index,
#     'probability': test_probability
# })
submission.to_csv('./answer/submission.csv', index=False)
```

Дополнительные задания


Задание 1. Связать номер дня с календарем.


Т.е. определить дату начала наблюдений

```python
transactions['tr_datetime'].head(10)
```

```python
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

transactions['day_number'] = (
    transactions['tr_datetime']
    .str.extract(r'^(\d+)')[0]
    .astype(int)
)

daily_counts = transactions.groupby('day_number').size()

plt.figure(figsize=(15, 5))
daily_counts.plot()

plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(50))

plt.title('число транзакций по дням наблюдения')
plt.xlabel('день')
plt.ylabel('кол-во транзакций')
plt.grid()
plt.show()

```

```python
import pandas as pd

mcc_codes = pd.read_csv('./data/tr_mcc_codes.csv', sep=';')

display(mcc_codes[mcc_codes['mcc_description'].str.contains('букет|флор|цветы', case=False, na=False)])

```

```python
transactions['day_number'] = (
    transactions['tr_datetime']
    .str.extract(r'^(\d+)')[0]
    .astype(int)
)

daily_counts = transactions.groupby('day_number').size()

subset = daily_counts.loc[150:180]

plt.figure(figsize=(15, 5))
subset.plot(marker='o')

plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(1))
plt.xticks(rotation=45)

plt.title('с 150 по 180 день')
plt.xlabel('день')
plt.ylabel('кол-во транзакций')
plt.grid()
plt.tight_layout()
plt.show()

```

```python
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

flowers = transactions[transactions['mcc_code'] == 5992]
flowers_daily = flowers.groupby('day_number').size()

plt.figure(figsize=(16, 5))
flowers_daily.plot()

plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(25))

plt.title('Флористика')
plt.xlabel('день наблюдения')
plt.ylabel('кол-во транзакций')
plt.grid(True, alpha=0.5)
plt.tight_layout()
plt.show()
```

```python
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

subset_spring = daily_counts.loc[200:225]

plt.figure(figsize=(15, 5))
subset_spring.plot(marker='o')

plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(1))
plt.xticks(rotation=45)


plt.title('проверка по 23 февраля и 8 марта')
plt.xlabel('день')
plt.ylabel('кол-во транзакций')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

```

```python
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

plt.figure(figsize=(16, 6))
daily_counts.plot()

plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(50))

plt.title('Число транзакций с проверкой по праздникам')
plt.xlabel('день наблюдения')
plt.ylabel('кол-во транзакций')
plt.legend()
plt.grid(True, alpha=0.5)
plt.tight_layout()
plt.show()

```

```python
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

flowers_sub = transactions[transactions['mcc_code'] == 5992].groupby('day_number').size().reindex(range(200, 236), fill_value=0)
daily_sub = transactions[transactions['mcc_code'] == 5814].groupby('day_number').size().reindex(range(200, 236), fill_value=0)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8), sharex=True)

flowers_sub.plot(ax=ax1, marker='o', color='green')
ax1.set_title('Флористика (MCC 5992)')
ax1.set_ylabel('кол-во транзакций')
ax1.grid(True)

daily_sub.plot(ax=ax2, marker='o', color='blue')
ax2.set_title('Повседневные траты (MCC 5814)')
ax2.set_ylabel('кол-во транзакций')
ax2.set_xlabel('день наблюдения')
ax2.grid(True)

for sunday in [205, 212, 219, 226, 233]:
    ax1.axvline(sunday, color='red', linestyle='-', alpha=0.6)
    ax2.axvline(sunday, color='red', linestyle='-', alpha=0.6, label='Воскресенье' if sunday == 205 else "")

ax2.legend()
plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(1))
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

```

```python
day = pd.Timestamp('2015-01-01')

start_date = day - pd.Timedelta(days=153)

print(start_date)
```

```python
transactions['calendar_date'] = (
    start_date +
    pd.to_timedelta(
        transactions['day_number'],
        unit='D'
    )
)

display(
    transactions[
        ['tr_datetime', 'day_number', 'calendar_date']
    ].head(10)
)
```

Задание 2. Декодировать суммы поступлений и списаний.


Подсказка: сумма транзакции в условных единицах (amount) получена из реальной суммы транзакции умноженной на некий 
"секретный" коэффициент.

```python
display(transactions[['amount']].head(20))
```

```python
top_amounts = transactions['amount'].value_counts().head(15).reset_index()
top_amounts.columns = ['amount', 'count']

base_amount = top_amounts.loc[0, 'amount'] 
top_amounts['ratio_to_base'] = (top_amounts['amount'] / base_amount).round(2)

display(top_amounts)
```

```python
#cортировка по возрастанию коэффициента 
top_amounts_sorted = top_amounts.sort_values('ratio_to_base').reset_index(drop=True)
display(top_amounts_sorted)
```

```python
candidate = 22.4592

transactions['test_decoded'] = (
    transactions['amount'] / candidate
)

display(
    transactions[['amount', 'test_decoded']].head(10)
)
```

```python
sample = transactions.loc[
    (transactions['amount'].abs() < 5000) & (transactions['amount'] != 0),
    'amount'
].to_numpy()

candidates = np.linspace(22.45, 22.47, 2001)
scores = []

for coef in candidates:
    decoded = sample / coef
    deviation = np.abs(decoded - np.round(decoded))
    scores.append(deviation.mean())

best_coef = candidates[np.argmin(scores)]

plt.figure(figsize=(14, 5))
plt.plot(candidates, scores, color='blue')
plt.axvline(best_coef, color='red', linestyle='-', label=f'Минимум ошибки: K = {best_coef:.4f}')
plt.title('среднее отклонение от целых рублей')
plt.xlabel('Кандидат на K')
plt.ylabel('ошибка округления')
plt.legend()
plt.grid(True, alpha=0.5)
plt.tight_layout()
plt.show()
```

```python
transactions['amount_rub'] = (transactions['amount'] / candidate).round(2)

display(transactions[['amount', 'amount_rub']].head(20))
```

Задание 3 (опционально). Выявить закономерности в поведении мужчин и женщин.


При разведочном анализе желательно построить гистограмы распределения транзакций по дням недели, по часам, по дням ... 


Для корректного сравнения используем доли транзакций внутри каждой группы пола.

```python
# Переносим customer_id из индекса в столбец
eda = transactions_train.reset_index()

# Удаляем gender, если он уже есть в таблице транзакций
eda = eda.drop(columns=['gender'], errors='ignore')

# Добавляем целевую переменную
labels = gender_train.reset_index()[['customer_id', 'gender']]

eda = eda.merge(
    labels,
    on='customer_id',
    how='inner'
)

# Выбираем нужные признаки
eda = eda[['customer_id', 'gender', 'day', 'hour', 'weekday']].copy()

print(eda.head())
```

```python
weekday_gender = pd.crosstab(
    eda['weekday'], eda['gender'], normalize='columns'
)

weekday_gender.plot(kind='bar', figsize=(10, 5))
plt.xlabel('День недели (0 — понедельник)')
plt.ylabel('Доля транзакций')
plt.title('Распределение транзакций по дням недели')
plt.legend(title='Пол')
plt.tight_layout()
plt.show()
```

```python
hour_gender = pd.crosstab(
    eda['hour'], eda['gender'], normalize='columns'
)
hour_gender.plot(kind='line', marker='o', figsize=(10, 5))
plt.xlabel('Час')
plt.ylabel('Доля транзакций')
plt.title('Распределение транзакций по часам')
plt.xticks(range(0, 24))
plt.legend(title='Пол')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

```python
day_gender = pd.crosstab(
    eda['day'], eda['gender'], normalize='columns'
)
day_gender.plot(figsize=(12, 5))
plt.xlabel('Номер дня наблюдений')
plt.ylabel('Доля транзакций')
plt.title('Распределение транзакций по дням наблюдений')
plt.legend(title='Пол')
plt.tight_layout()
plt.show()
```

### В итоге:
> Обнаружено 6468 уникальных клиентов, из которых для 3603 известен пол, а для 2865 он неизвестен. Для обучения модели использовались клиенты с известной целевой переменной.
* Модель показала ROC AUC 0.871 ± 0.010 - по результатам кросс-валидации => хорошее качество классификации.
* Cущественную роль в предсказании играют MCC(категории торговых точек), средняя сумма транзакций, типы операций и временные характеристики.
* Распределения транзакций по дням недели у двух классов в целом похожи, однако имеются небольшие различия в отдельных днях. По часам заметны более выраженные различия: у класса 1 выше доля транзакций в полночь, а у класса 0 — в некоторые дневные часы.


### Выводы:
1) Банковские транзакции содержат информацию о поведенческих особенностях клиентов. По истории расходов, поступлений, типам операций и времени их совершения можно сформировать признаки, позволяющие описывать индивидуальные особенности финансового поведения.
2) Временные характеристики транзакций являются информативными. Распределение операций по часам, дням недели и периодам активности помогает выявить привычки клиентов. Повседневное финансовое поведение может отличаться по времени совершения покупок и операций.
3) Типы транзакций и MCC-коды позволяют более детально описать поведение клиентов. Они отражают категории операций и направления расходов, благодаря чему модель получает информацию не только о суммах, но и о характере финансовой деятельности.
4) Модель машинного обучения позволяет объединить множество поведенческих признаков для прогнозирования пола клиента. Использование XGBoost позволяет учитывать сложные зависимости между признаками, а ROC AUC и кросс-валидация помогают оценить качество модели и способность различать классы.
5) Пол клиента нельзя достоверно определять по одной отдельной транзакции или характеристике.Более информативным является совокупный анализ истории операций, поскольку отдельные финансовые действия не обязательно отражают устойчивые поведенческие закономерности.


### Источники
1. [Python And Data Analysis: Final Project — Kaggle](https://www.kaggle.com/competitions/python-and-analyze-data-final-project) — оригинальная постановка 
2. [XGBoost Python API Reference](https://xgboost.readthedocs.io/en/stable/python/python_api.html) — документация по обучению модели и кросс-валидации xgboost.cv(включая early stopping)
3. [XGBoost: Python Package Introduction](https://xgboost.readthedocs.io/en/stable/python/python_intro.html) — понимание интерфейса DMatrix и обучения модели XGBoost
4. [GroupBy user guide](https://pandas.pydata.org/docs/user_guide/groupby.html) - группировка транзакций по клиентам и вычисление агрегированных признаков
5. [Scikit-learn: roc_auc_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html) — описание метрики ROC AUC. Для оценки качества бинарной классификации.
6. [Scikit-learn: Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html) — принципы кросс-валидации и оценки обобщающей способности модели.
7. [Pandas: Working with text data](https://pandas.pydata.org/docs/user_guide/text.html) — обработка строковых данных о времени транзакций и извлечения временных характеристик.
8. [An Introduction to Statistical Learning](https://www.statlearning.com/) — основы статистического обучения. Для задач классификации, обучению моделей, переобучению и оценке качества прогнозирования.
9. [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course) — изучение основных этапов построения ML-моделей, подготовки признаков, бинарной классификации и оценки результатов.
