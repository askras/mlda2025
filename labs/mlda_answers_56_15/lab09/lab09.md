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

ЛР№9 "Деревья решений"

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from typing import Iterable, List, Tuple

from sklearn.model_selection import train_test_split
```

```python
# Загрузим набор данных по недвижимости в Бостоне
data = pd.read_csv('boston_house_prices.csv')
data.head()
```

Набор данных недвижимости в районах Бостона, используется для предсказания следующих целевых переменных: средняя 
стоимость дома (MEDV) и уровень закиси азота (NOX).

```python
feature_names = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']

X = pd.DataFrame(data, columns=feature_names, index=range(len(data)))
y = pd.DataFrame(data, columns=['MEDV'], index=range(len(data)))

X['target'] = y
```

```python
X_train, X_test = train_test_split(X, test_size=0.25, random_state=13)
```

Задание 1:

```python
def H(R: np.array) -> float:
    """Критерий информативности — MSE (среднеквадратичное отклонение целевой
    переменной в вершине). Последний столбец — целевое значение."""
    y = R[:, -1]
    return float(np.mean((y - y.mean()) ** 2))


def split_node(R: np.array, feature: str, t: float) -> Iterable[np.array]:
    """Разбиение по признаку feature с порогом t:
       левая часть — x_j <= t, правая — x_j > t."""
    idx = feature_names.index(feature)
    mask = R[:, idx] <= t
    return R[mask], R[~mask]


def Q(R: np.array, feature: str, t: float) -> float:
    """Функционал качества разбиения (взвешенная MSE двух частей)."""
    left, right = split_node(R, feature, t)
    if len(left) == 0 or len(right) == 0:
        return np.inf
    return len(left) / len(R) * H(left) + len(right) / len(R) * H(right)
```

Задание 2:

```python
R_train = X_train.values          
feature = 'LSTAT'

idx = feature_names.index(feature)
uniq = np.unique(R_train[:, idx])
thresholds = (uniq[:-1] + uniq[1:]) / 2
qs = [Q(R_train, feature, t) for t in thresholds]

plt.figure(figsize=(10, 5))
plt.plot(thresholds, qs)
plt.xlabel(f'threshold по признаку {feature}')
plt.ylabel('Q(R, j, t)')
plt.title(f'Критерий ошибки в зависимости от порога для {feature}')
plt.grid(True)
plt.show()
```

Задание 3:

```python
def get_optimal_split(R: np.array, feature: str) -> Tuple[float, List[float]]:
    idx = feature_names.index(feature)
    uniq = np.unique(R[:, idx])
    if len(uniq) < 2:
        return None, []
    thresholds = (uniq[:-1] + uniq[1:]) / 2
    qs = [Q(R, feature, t) for t in thresholds]
    best_i = int(np.argmin(qs))
    return float(thresholds[best_i]), qs
```

Задание 4: 

```python
results = {}
for f in feature_names:
    t, qs = get_optimal_split(R_train, f)
    if len(qs) > 0:
        results[f] = (t, min(qs))

best_feature = min(results, key=lambda f: results[f][1])
best_t, best_q = results[best_feature]

print(f"Лучший признак: {best_feature}")
print(f"Оптимальный порог t = {best_t:.4f}")
print(f"Значение Q = {best_q:.4f}")

# отсортируем признаки по качеству
for f, (t, q) in sorted(results.items(), key=lambda kv: kv[1][1])[:5]:
    print(f"  {f:8s} t = {t:.4f} Q = {q:.4f}")
```

Q(t) гр-к

```python
idx = feature_names.index(best_feature)
uniq = np.unique(R_train[:, idx])
thresholds = (uniq[:-1] + uniq[1:]) / 2
qs = [Q(R_train, best_feature, t) for t in thresholds]

plt.figure(figsize=(10, 5))
plt.plot(thresholds, qs, label='Q(t)')
plt.axvline(best_t, color='red', linestyle='--',
            label=f'оптимальный t = {best_t:.4f}, Q = {best_q:.4f}')
plt.xlabel(f'threshold по {best_feature}')
plt.ylabel('Q')
plt.title(f'Критерий ошибки для лучшего признака {best_feature}')
plt.legend(); plt.grid(True); plt.show()
```

Задание 5:

```python
idx = feature_names.index(best_feature)

plt.figure(figsize=(10, 6))
plt.scatter(R_train[:, idx], R_train[:, -1], alpha=0.5, s=20)
plt.axvline(best_t, color='red', linestyle='--',
            label=f'порог t = {best_t:.4f}')
plt.xlabel(best_feature)
plt.ylabel('MEDV (целевая переменная)')
plt.title(f'Диаграмма рассеяния MEDV от {best_feature} и порог разбиения')
plt.legend(); plt.grid(True); plt.show()
```

Задание 6:

```python
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error

X_tr = X_train[feature_names]
y_tr = X_train['target']
X_te = X_test[feature_names]
y_te = X_test['target']

model = DecisionTreeRegressor(max_depth=3, random_state=13)
model.fit(X_tr, y_tr)

pred_tr = model.predict(X_tr)
pred_te = model.predict(X_te)

print(f"R^2 train: {model.score(X_tr, y_tr):.4f}")
print(f"R^2 test : {model.score(X_te, y_te):.4f}")
print(f"MSE train: {mean_squared_error(y_tr, pred_tr):.4f}")
print(f"MSE test : {mean_squared_error(y_te, pred_te):.4f}")

print(f"\nКорневой признак: {feature_names[model.tree_.feature[0]]}, "
      f"порог: {model.tree_.threshold[0]:.4f}")
```

Источники:
* [Решающие деревья](https://education.yandex.ru/handbook/ml/article/reshayushchiye-derevya) — Решающие деревья
* [sklearn.tree.DecisionTreeRegressor](https://scikit-learn.org/1.1/modules/generated/sklearn.tree.DecisionTreeRegressor.html) — sklearn.tree.DecisionTreeRegressor
* [Дерево решений CART (Classification and Regressoin Tree)](https://habr.com/ru/articles/801515/) — Деревья решений: принцип работы
