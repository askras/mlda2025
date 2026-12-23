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

ЛР№6 "Метрики качества для регрессии"

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

pd.set_option('display.max_columns', 500)
```

```python
data = pd.read_csv('./data/data_set.csv', delimiter=';')
```

```python
data.head()
```

```python
data.info()
```

Генерируем данные

```python
# Create the dataset
X = np.linspace(0, 6, 200)[:, np.newaxis]
y = np.sin(X).ravel() + np.sin(6 * X).ravel() + np.random.RandomState(1).normal(0, 0.1, X.shape[0]) + 3
```

```python
X[:5]
```

```python
y[:5]
```

Train/Test Split

```python
from sklearn.model_selection import train_test_split

# Split data into train and test samples
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)
```

Обучаем регрессоры

```python
# Import kNN regressor
from sklearn.neighbors import KNeighborsRegressor

# Create object of the regressor's class
knn_reg = KNeighborsRegressor(n_neighbors=10)

# Fit the regressor
knn_reg.fit(X_train, y_train)
```

```python
# Import Decision Tree regressor
from sklearn.tree import DecisionTreeRegressor

# Create object of the regressor's class
dt_reg = DecisionTreeRegressor(criterion='squared_error', splitter='best', max_depth=4, 
                            min_samples_split=2, min_samples_leaf=1)

# Fit the regressor
dt_reg.fit(X_train, y_train)
```

```python
# Import Linear Regression regressor
from sklearn.linear_model import LinearRegression

# Create object of the regressor's class
linreg = LinearRegression()

# Fit the regressor
linreg.fit(X_train, y_train)
```

Прогнозы

```python
# kNN
y_test_knn_reg = knn_reg.predict(X_test)

# DT
y_test_dt_reg = dt_reg.predict(X_test)

# LinReg
y_test_linreg = linreg.predict(X_test)
```

```python
plt.figure(figsize=(15, 6))
plt.scatter(X_test[:, 0], y_test, color='0', label='Truth')

sortd_inds = np.argsort(X_test[:, 0])
plt.plot(X_test[sortd_inds, 0], y_test_knn_reg[sortd_inds], linewidth=3, color='b', label='kNN')
plt.plot(X_test[sortd_inds, 0], y_test_dt_reg[sortd_inds], linewidth=3, color='r', label='DT')
plt.plot(X_test[sortd_inds, 0], y_test_linreg[sortd_inds], linewidth=3, color='g', label='LinReg')

plt.xlabel('X', size=18)
plt.ylabel('y', size=18)
plt.legend(loc='best', fontsize=14)
plt.grid()
plt.show()
```

Метрики качества

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, mean_squared_log_error

def regression_quality_metrics_report(y_true, y_pred):
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred)) # корень из среднего квадрата ошибки
    mae = mean_absolute_error(y_true, y_pred)# средняя абсолютная ошибка
    rse = 1 - r2_score(y_true, y_pred) # относительная квадратичная ошибка
    rae = np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true - np.mean(y_true))) # относительная абсолютная ошибка
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100 # средняя абсолютная ошибка в процентах
    rmsle = np.sqrt(mean_squared_log_error(np.abs(y_true), np.abs(y_pred))) # Корень из среднего квадрата ошибки
    
    return [rmse, mae, rse, rae, mape, rmsle]
```

```python
metrics_report = pd.DataFrame(columns=['RMSE', 'MAE', 'RSE', 'RAE', 'MAPE', 'RMSLE'])

metrics_report.loc['kNN', :] = regression_quality_metrics_report(y_test, y_test_knn_reg) #
metrics_report.loc['DT', :] = regression_quality_metrics_report(y_test, y_test_dt_reg) #
metrics_report.loc['LinReg', :] = regression_quality_metrics_report(y_test, y_test_linreg) #

metrics_report
```

**Вопросы:**
1) Какой регрессор лучше? <br/>
Судя по графику и таблице метрик, лучшим регрессором является kNN (k-ближайших соседей). У него самые низкие показатели ошибок (RMSE, MAE, MAPE). Если посмотреть на визуализацию, kNN лучше всего повторяет сложную нелинейную волнообразную структуру данных. Линейная регрессия предсказуемо показала худший результат, так как она строит прямую линию и не способна уловить волны. Дерево решений справилось чуть лучше линейной регрессии, но его предсказания выглядят как "ступеньки".
2) Как вы можете улучшить качество моделей? <br/>
    2.1) Настройка гиперпараметров: Для kNN можно подобрать оптимальное число соседей (параметр n_neighbors), а для Дерева решений — оптимальную глубину (max_depth).<br/>
    2.2) Добавление полиномиальных признаков: Для линейной регрессии можно создать новые признаки (X^2, X^3 и т.д.). Это превратит её в полиномиальную регрессию, которая сможет описывать волны.<br/>
    2.3) Использование более сложных моделей: Например, случайный лес (Random Forest) или градиентный бустинг (Gradient Boosting), которые отлично улавливают сложные нелинейные зависимости.
3) Как вы можете объяснить поведение регрессоров? <br/>
    3.1) Линейная регрессия: Ищет прямую линию, которая минимизирует сумму квадратов ошибок. Так как данные имеют сложную форму (две синусоиды), прямая линия проходит "сквозь" них, давая большую ошибку. <br/>
    3.2) Дерево решений: Делит пространство признака X на отрезки. В каждом отрезке оно предсказывает среднее значение. Из-за этого график выглядит как ступенчатая функция (ступеньки). Оно не может предсказать плавную кривую, но неплохо улавливает общий тренд. <br/>
    3.3) kNN (k-ближайших соседей): Для каждой точки находит k ближайших соседей из обучающей выборки и берет их среднее значение. Благодаря этому он гибко "обтекает" локальные изменения данных и лучше всех повторяет изгибы синусоиды.
4) Что будет, если изменить их гиперпараметры? <br/>
    4.1) Для Линейной регрессии: У неё нет гиперпараметров, которые влияли бы на форму. Единственный способ её изменить — добавить полиномиальные признаки. <br/>
    4.2) Для Дерева решений: Если сделать глубину очень большой, дерево разобьет данные на крошечные кусочки и запомнит тренировочную выборку - приведет к переобучению. Если слишком маленькой — оно просто не сможет построить нужное количество ступенек, то есть получится недообучение. <br/>
    4.3) Для kNN: Если поставить слишком маленькое значение, модель будет запоминать шум - переобучение. Если поставить слишком большое, график станет слишком гладким и потеряет волнообразную форму - недообучение.


**Источники**
1. [Scikit-learn: Regression metrics](https://scikit-learn.rg/stable/modules/model_evaluation.html#regression-metrics) — Официальная документация библиотеки scikit-learn` с описанием всех метрик регрессии (MSE, MAE, MAPE, R2 и др.) и формулами их расчета.
2. [Хабр (ODS): Введение в машинное обучение (Регрессия)](https://habr.com/ru/companies/ods/articles/323908/) — Базовый учебник по машинному обучению от сообщества Open Data Science, в котором подробно разбираются принципы работы линейной регрессии и kNN.
3. [Kaggle: Understanding the Metric RMSLE](https://www.kaggle.com/code/carlolepelaars/understanding-the-metric-rmsle) — Практический разбор метрики RMSLE (Root Mean Squared Logarithmic Error), объяснение того, зачем нужен логарифм и как эта метрика ведет себя на выбросах.
4. [Scikit-learn: Nearest Neighbors Regression](https://scikit-learn.org/stable/auto_examples/neighbors/plot_regression.html) — Официальный пример от разработчиков `scikit-learn`, демонстрирующий визуализацию работы kNN-регрессора и влияние параметра n_neighbors на форму предсказания.
5. [Воронцов К.В. Математические методы обучения по прецедентам](http://www.machinelearning.ru/wiki/images/6/6d/Voron-ML-1.pdf) — Классический академический учебник (лекции Воронцова), в котором дается строгое математическое обоснование метода наименьших квадратов и функции потерь для задач регрессии.
