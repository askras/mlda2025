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

ЛР№10 "Ансамблевые методы в машинном обучении"

```python
import warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")

import numpy as np
import time
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    r2_score,
    classification_report,
    ConfusionMatrixDisplay,
)

# Бустинг — классификация/регрессия
from sklearn.ensemble import GradientBoostingClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import GradientBoostingRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

# Базовые модели для ансамблей
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

# Ансамбли
from sklearn.ensemble import VotingClassifier, StackingClassifier
```

```python
# Загрузка датасета
faces = fetch_olivetti_faces()
images = faces.images  # Изображения размером 64x64
labels = faces.target  # Метки классов (номера людей)

# Отображение первых пяти изображений и их классов
fig, axes = plt.subplots(1, 5, figsize=(20, 4))

for i in range(5):
    image = images[10*i]
    label = labels[10*i]
    axes[i].imshow(image, cmap='gray')
    axes[i].set_title(f'Класс {label}')
    axes[i].axis('off')

plt.tight_layout()
plt.show();
```

Задание 1: Классификация лиц из набора данных Olivetti Faces с помощью алгоритмов градиентного бустинга

```python
from sklearn.decomposition import PCA

faces = fetch_olivetti_faces()
X = faces.images.reshape(len(faces.images), -1) / 255.0
y = faces.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

pca = PCA(n_components=100, random_state=42)
X_train_p = pca.fit_transform(X_train)
X_test_p = pca.transform(X_test)

models = {
    "LightGBM": LGBMClassifier(n_estimators=100, random_state=42, verbose=-1),
    "XGBoost": XGBClassifier(n_estimators=100, random_state=42, eval_metric='mlogloss'),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
}

results = {}
for name, model in models.items():
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = (acc, train_time)

    print(f"\n{name}: ")
    print(f"Accuracy: {acc:.4f}, время обучения: {train_time:.2f} с")
    print(classification_report(y_test, y_pred, zero_division=0))

    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, colorbar=False)
    ax.set_title(f"Матрица ошибок — {name}")
    plt.show()

print("\n Итог:")
for name, (acc, t) in results.items():
    print(f"{name:20s} accuracy={acc:.4f}, time={t:.2f}с")
```

Задание 2: Классификация лиц из набора Olivetti Faces с помощью ансамбля классификаторов VotingClassifier

```python
X = faces.images.reshape(len(faces.images), -1) / 255.0
y = faces.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

pca = PCA(n_components=100, random_state=42)
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)

base_models = [
    ("lr", LogisticRegression(max_iter=1000)),
    ("dt", DecisionTreeClassifier(random_state=42)),
    ("knn", KNeighborsClassifier(n_neighbors=5)),
    ("nb", GaussianNB()),
]

voting = VotingClassifier(estimators=base_models, voting='hard')

all_models = dict(base_models)
all_models["Voting"] = voting

for name, model in all_models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n{name}: ")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, zero_division=0))

    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, colorbar=False)
    ax.set_title(f"Матрица ошибок — {name}")
    plt.show()
```

Задание 3: Классификация лиц из набора Olivetti Faces с помощью ансамбля классификаторов StackingClassifier

```python
X = faces.images.reshape(len(faces.images), -1) / 255.0
y = faces.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

base_models = [
    ("lr", LogisticRegression(max_iter=1000)),
    ("dt", DecisionTreeClassifier(random_state=42)),
    ("knn", KNeighborsClassifier(n_neighbors=5)),
    ("nb", GaussianNB()),
]

stacking = StackingClassifier(
    estimators=base_models,
    final_estimator=LogisticRegression(max_iter=1000),
    cv=5,
)

all_models = dict(base_models)
all_models["Stacking"] = stacking

for name, model in all_models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n{name}: ")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, zero_division=0))

    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, colorbar=False)
    ax.set_title(f"Матрица ошибок — {name}")
    plt.show()
```

Задание 4 (необязательное): Предсказание нижней половины лица по верхней с помощью алгоритмов градиентного 
бустинга

```python
from sklearn.decomposition import PCA
from sklearn.multioutput import MultiOutputRegressor

faces = fetch_olivetti_faces()
images = faces.images
n_samples = images.shape[0]

upper_half = images[:, :32, :]
lower_half = images[:, 32:, :]

X = upper_half.reshape((n_samples, -1)) / 255.0
y = lower_half.reshape((n_samples, -1)) / 255.0

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

pca_X = PCA(n_components=100, random_state=42)
X_train = pca_X.fit_transform(X_train)
X_test = pca_X.transform(X_test)

pca_y = PCA(n_components=50, random_state=42)
y_train_p = pca_y.fit_transform(y_train)
y_test_p = pca_y.transform(y_test)

models = {
    "LightGBM": MultiOutputRegressor(
        LGBMRegressor(n_estimators=50, random_state=42, verbose=-1)
    ),
    "XGBoost": MultiOutputRegressor(
        XGBRegressor(n_estimators=50, random_state=42)
    ),
    "GradientBoosting": MultiOutputRegressor(
        GradientBoostingRegressor(n_estimators=50, random_state=42)
    ),
}

results = {}
for name, model in models.items():
    t0 = time.time()
    model.fit(X_train, y_train_p)
    train_time = time.time() - t0

    y_pred_p = model.predict(X_test)
    y_pred = pca_y.inverse_transform(y_pred_p)

    r2 = r2_score(y_test, y_pred)
    results[name] = (r2, train_time)
    print(f"{name:20s} R^2={r2:.4f}, time={train_time:.2f}с")
```

```python
best_name = max(results, key=lambda k: results[k][0])
best_model = models[best_name]
y_pred_p = best_model.predict(X_test)
y_pred = pca_y.inverse_transform(y_pred_p)

fig, axes = plt.subplots(3, 3, figsize=(10, 10))
for i in range(3):
    upper = pca_X.inverse_transform(X_test[i:i+1]).reshape(32, 64)  # либо сохранить X_test_raw заранее
    real_lower = y_test[i].reshape(32, 64)
    pred_lower = y_pred[i].reshape(32, 64)

    axes[i, 0].imshow(upper, cmap='gray');       axes[i, 0].set_title("Верх");             axes[i, 0].axis('off')
    axes[i, 1].imshow(real_lower, cmap='gray');  axes[i, 1].set_title("Реальная низ");     axes[i, 1].axis('off')
    axes[i, 2].imshow(pred_lower, cmap='gray');  axes[i, 2].set_title("Предсказанная низ"); axes[i, 2].axis('off')
plt.suptitle(f"Лучшая модель: {best_name}")
plt.tight_layout()
plt.show()
```

<!-- #region -->
## Источники:

1. [fetch_olivetti_faces](https://scikit-learn.org/1.5/modules/generated/sklearn.datasets.fetch_olivetti_faces.html) - объясняет структуру возвращаемого объекта
 

2. [PCA](https://scikit-learn.org/0.18/modules/generated/sklearn.decomposition.PCA.html) - использовалось при добавлении PCA для ускорения обучения 
 
3. [MultiOutputRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.multioutput.MultiOutputRegressor.html) - источник для решения ошибки в 4-ом задании (y should be a 1d) array)

4. [Gradient Boosting](https://scikit-learn.org/stable/_sources/modules/ensemble.rst.txt) - для обоснования параметров GradientBoostingClassifier и GradientBoostingRegressor

5. [Voting и Stacking](https://scikit-learn.org/stable/_sources/modules/ensemble.rst.txt) - писывает VotingClassifier (голосование — hard/soft) и StackingClassifier (обучение метаклассификатора на выходах базовых моделей)

6. [LightGBM Python API](https://raw.githubusercontent.com/lightgbm-org/LightGBM/35440b9cb9eeba67675006090de24f1c1533db2c/docs/Python-API.md) - для корректной настройки LGBMClassifier и LGBMRegressor

7. [XGBoost](https://raw.githubusercontent.com/dmlc/xgboost/b9649e7b8eb73a9679816e8f3986f335cdf850a2/python-package/xgboost/sklearn.py) - объясняет, почему параметр use_label_encoder больше не используется в новых версиях XGBoost(вызвало предупреждение при первом запуске)
<!-- #endregion -->
