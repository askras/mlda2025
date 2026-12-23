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

ЛР№7 "Логистическая регрессия и метод ближайших соседей"

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mlxtend.plotting import plot_decision_regions
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
```

```python
from sklearn.datasets import load_iris
iris = load_iris(as_frame=True)

data = iris['data']
y = iris['target'].values
```

```python
data.head()
```

```python
y[:5]
```

Задание 1.

```python
y_binary = (y == 1).astype(int)
```

Задание 2.


Будем работать с двумя признаками: sepal length (cm) и sepal width (cm). Построим диаграмму рассеяния по тренировочной выборке и убедитесь, что данные линейно не разделимы.

```python
X = data[['sepal length (cm)', 'sepal width (cm)']].values
```

```python
# делим данные на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=123)
```

```python
from sklearn.preprocessing import StandardScaler

ss = StandardScaler()
ss.fit(X_train, y_train) # считаем \mu и \sigma

# делаем преобразование данных
X_train_ss = ss.transform(X_train)
X_test_ss = ss.transform(X_test)
```

```python
plt.scatter(X_train_ss[:, 0], X_train_ss[:, 1], c=y_train)
plt.show()
```

Задание 3.


Сравним качество для KNN и логрега.

```python
knn = KNeighborsClassifier(n_neighbors=5)
logreg = LogisticRegression()
```

Обучение

```python
# Решение
# Обучите классификаторы

knn.fit(X_train_ss, y_train)
logreg.fit(X_train_ss, y_train);
```

Прогноз метки класса

```python
# Получите прогнозы для тестовой выборки

y_test_pred_knn = knn.predict(X_test_ss) # 
y_test_pred_logreg = logreg.predict(X_test_ss)  # 
```

```python
y_test_pred_knn[:5]
```

```python
y_test_pred_logreg[:5]
```

Прогноз вероятности класса

```python
# получите прогнозы для тестовой выборки
y_test_proba_knn = knn.predict_proba(X_test_ss)  #
y_test_proba_logreg = logreg.predict_proba(X_test_ss)  # 
```

```python
y_test_proba_knn[:5]
```

```python
y_test_proba_logreg[:5]
```

Метрика качества

```python
from sklearn.metrics import accuracy_score
print(f'KNN: {accuracy_score(y_test, y_test_pred_knn)}')
print(f'LogReg: {accuracy_score(y_test, y_test_pred_logreg)}')
```

Строим разделяющую поверность

```python
plt.figure(figsize=(12,8))
plot_decision_regions(X_train_ss, y_train, clf=knn, legend=2)
plt.title('Разделяющая поверхность для KNN')
```

```python
plt.figure(figsize=(12,8))
plot_decision_regions(X_train_ss, y_train, clf=logreg, legend=2)
plt.title('Разделяющая поверхность для логрега')
```

Задание 4.

```python
# Здесь должен быть ваш код

logreg_1 = LogisticRegression(C=0.01)  # C=0.01
logreg_2 = LogisticRegression(C=0.05)  # C=0.05
logreg_3 = LogisticRegression(C=10)  # C=10
```

```python
fig, axes = plt.subplots(ncols=3, figsize=(12, 8))
pipes = [logreg_1, logreg_2, logreg_3]

for ind, clf in enumerate(pipes):
    clf.fit(X_train_ss, y_train)
    y_test_pred = clf.predict(X_test_ss)
    score = accuracy_score(y_test, y_test_pred)
    print(f"Правильность при C={clf.get_params()['C']}: ", score)
    fig = plot_decision_regions(X_train_ss, y_train, clf=clf, legend=2, ax=axes[ind])
    fig.set_title(f"C={clf.get_params()['C']}", fontsize=16)
```

Задание 5.

```python
# Здесь должен быть ваш код

knn_1 = KNeighborsClassifier(n_neighbors=1) # n_neighbors=1
knn_2 = KNeighborsClassifier(n_neighbors=5) # n_neighbors=5
knn_3 = KNeighborsClassifier(n_neighbors=50) # n_neighbors=50
```

```python
fig, axes = plt.subplots(ncols=3, figsize=(12, 8))
pipes = [knn_1, knn_2, knn_3]

for ind, clf in enumerate(pipes):
    clf.fit(X_train_ss, y_train)
    y_test_pred = clf.predict(X_test_ss)
    score = accuracy_score(y_test, y_test_pred)
    print(f"Правильность при n_neighbors={clf.get_params()['n_neighbors']}: ", score)
    fig = plot_decision_regions(X_train_ss, y_train, clf=clf, legend=2, ax=axes[ind])
    fig.set_title(f"n_neighbors={clf.get_params()['n_neighbors']}", fontsize=16)
```

Дополнительные задания


1. Зачем мы используем StandardScaler? Что будет, если один из входных признаков умножить на 10^6?


KNN использует расстояния - если признак умножить на 10^6, он станет доминировать, и евклидово расстояние будет определяться только им. Модель будет работать плохо.

```python
X_train_bad = X_train.copy()
X_train_bad[:, 1] = X_train_bad[:, 1] * 10**6
ss_bad = StandardScaler()
X_train_bad_ss = ss_bad.fit_transform(X_train_bad)
print("Восстановленный масштаб:", X_train_bad_ss[0])
```

2. Найдите оптимальное значение для параметра регуляризации C логистической регрессии

```python
c_values = [0.001, 0.01, 0.1, 1, 10, 100]
best_c = None
best_score = 0
for c in c_values:
    lr = LogisticRegression(C=c)
    lr.fit(X_train_ss, y_train)
    score = accuracy_score(y_test, lr.predict(X_test_ss))
    if score > best_score:
        best_score = score
        best_c = c
print(f"Оптимальное C: {best_c}, Accuracy: {best_score}")
```

3. Найдите оптимальное количество соседей K в методе ближайших соседей

```python
k_values = range(1, 31)
best_k = None
best_score_k = 0
for k in k_values:
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    knn_temp.fit(X_train_ss, y_train)
    score = accuracy_score(y_test, knn_temp.predict(X_test_ss))
    if score > best_score_k:
        best_score_k = score
        best_k = k
print(f"Оптимальное K: {best_k}, Accuracy: {best_score_k}")
```

Нелинейные поверхности

```python
from sklearn.datasets import make_circles

X, y = make_circles(n_samples=200, shuffle=True, noise = 0.1, factor=0.1)
```

```python
plt.scatter(X[:, 0], X[:, 1], c=y);
```

```python
# делим данные на обучение и тест
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=123)
```

```python
# обучаем модель
logreg = LogisticRegression()
logreg.fit(X_train, y_train);
```

```python
plt.figure(figsize=(12,8))
plot_decision_regions(X_train, y_train, clf=logreg, legend=2)
plt.title('Разделяющая поверхность для логрега');
```

Добавим новый признак


 X_3 = (X_1)^2 + (X_2)^2 

```python
X1 = X[:,0]
X2 = X[:,1]
X3 = X1**2+X2**2

X_new = np.c_[X1, X2, X3]
```

```python
# делим данные на обучение и тест
X_train, X_test, y_train, y_test = train_test_split(X_new, y, test_size=0.3, random_state=123)
```

Логистическая регрессия

```python
# обучаем модель
logreg = LogisticRegression()
logreg.fit(X_train, y_train);
```

```python
# Plot desicion border

x0, x1 = np.meshgrid(np.arange(-1.5, 1.5, 0.01), np.arange(-1.5, 1.5, 0.01))
xx0, xx1 = x0.ravel(), x1.ravel()
X_grid = np.c_[xx0, xx1, xx0**2 + xx1**2]

y_pred = logreg.predict(X_grid)
y_pred = y_pred.reshape(x0.shape)

plt.figure(figsize=(12,8))
plt.contourf(x0, x1, y_pred, levels=1, cmap=plt.cm.seismic, alpha=0.2)
plt.colorbar()
plt.scatter(X[y==0,0], X[y==0, 1], c='b')
plt.scatter(X[y==1,0], X[y==1, 1], c='r');
```

```python
# Plot desicion border

x0, x1 = np.meshgrid(np.arange(-1.5, 1.5, 0.01), np.arange(-1.5, 1.5, 0.01))
xx0, xx1 = x0.ravel(), x1.ravel()
X_grid = np.c_[xx0, xx1, xx0**2 + xx1**2]

y_pred = logreg.predict_proba(X_grid)[:, 1]
y_pred = y_pred.reshape(x0.shape)

plt.figure(figsize=(12,8))
plt.contourf(x0, x1, y_pred, levels=20, cmap=plt.cm.seismic, alpha=0.5)
plt.colorbar()
plt.scatter(X[y==0,0], X[y==0, 1], c='0')
plt.scatter(X[y==1,0], X[y==1, 1], c='0');
```

Метод ближайших соседей


Задание 6. Реализуйте аналогичные вычисления для метода ближайших соседей

```python
# Здесь должен быть ваш код

knn_new = KNeighborsClassifier(n_neighbors=5)
knn_new.fit(X_train, y_train)

y_pred_knn = knn_new.predict(X_grid)
y_pred_knn = y_pred_knn.reshape(x0.shape)

plt.figure(figsize=(12,8))
plt.contourf(x0, x1, y_pred_knn, levels=1, cmap=plt.cm.seismic, alpha=0.2)
plt.colorbar()
plt.scatter(X[y==0,0], X[y==0, 1], c='b')
plt.scatter(X[y==1,0], X[y==1, 1], c='r');
plt.title('Разделяющая пов-ть для KNN')
plt.show()
```

### Источники

1. [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)

2. [параметр C в логистической регрессии](https://stackoverflow.com/questions/22851316/what-is-the-inverse-of-regularization-strength-in-logistic-regression-how-shoul)

3. [KNeighborsClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html) -

4. [StandardScaler и важность масштабирования](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_scaling_importance.html) 

5. [make_circles](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_circles.html) 

6. [Учебник Hands ML](https://www.oreilly.com/library/view/hands-on-machine-learning/9781492032632/) 

7. [классификация методом k-ближайших соседей](https://loginom.ru/blog/knn)
