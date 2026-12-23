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

ЛР№11 "Random forest (Случайный лес)"


Задание 1. Обучите классификатор Random Forest для решения задачи бинарной классификации: 
для каждого человека научиться предсказывать, выживет ли он при крушении Титаника.


Импортируем датасет

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay


train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')
```

Производим разведовательный анализ данных


1. Размер обучающей выборки:

```python
display(train_df.head())
```

2. Информация о типах данных и пропусках:

```python
train_df.info()
```

3. Статистика по числовым признакам:

```python
display(train_df.describe())
```

4. Баланс классов

```python
print(train_df['Survived'].value_counts(normalize=True))
```

5. Пропущенные значения

```python
plt.figure(figsize=(10, 4))
sns.heatmap(train_df.isnull(), cbar=False, cmap='viridis')
plt.show()
```

Сформируем обучающую и тестовую выборки:

```python
X = train_df.drop('Survived', axis=1)
y = train_df['Survived']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"train: {X_train.shape}")
print(f"test: {X_test.shape}")
```

Feature Engineering

```python
def preprocess_data(df):
    df = df.copy()
    
    df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
    df['Title'] = df['Title'].replace(['Lady', 'Countess', 'Capt', 'Col', 'Don', 'Dr',
                                       'Major', 'Rev', 'Sir', 'Jonkheer', 'Dona'], 'Rare')
    
    df['Title'] = df['Title'].replace(['Mlle', 'Ms'], 'Miss')
    df['Title'] = df['Title'].replace('Mme', 'Mrs')
    
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    
    df['Age'] = df.groupby('Title')['Age'].transform(lambda x: x.fillna(x.median()))
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    df = pd.get_dummies(df, columns=['Embarked', 'Title'], drop_first=True)

    drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    return df

X_train_processed = preprocess_data(X_train)
X_test_processed = preprocess_data(X_test)

# Выравнивание
X_train_processed, X_test_processed = X_train_processed.align(
    X_test_processed, join='left', axis=1, fill_value=0
)

print("после обработки:")
print(X_train_processed.columns.tolist())
```

Построение базовой модели:

```python
rf_base = RandomForestClassifier(random_state=42, n_jobs=-1)
rf_base.fit(X_train_processed, y_train)

y_pred_base = rf_base.predict(X_test_processed)
print(f"Accuracy Оценка точности модели: {accuracy_score(y_test, y_pred_base):.4f}")
```

Оценка точности модели:


Напишите функцию, принимающую на вход аргументы y_pred, y_test и выполняющую визуализацию матрицы ошибок и 
отчета классификации

```python
def evaluate_model(y_pred, y_test):
    print(classification_report(y_test, y_pred, target_names=['Погиб (0)', 'Выжил (1)']))
    
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        display_labels=['Погиб (0)', 'Выжил (1)'],
        cmap='Blues', ax=ax, colorbar=False
    )
    ax.set_title('Матрица ошибок')
    plt.tight_layout()
    plt.show()
```

Оцените точность модели:

```python
evaluate_model(y_pred_base, y_test)
```

Настройка гиперпараметров модели:


RandomSearchCV

```python
param_distributions = {
    'n_estimators': [50, 100, 200, 300, 500],
    'max_depth': [None, 5, 10, 15, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', None],
    'bootstrap': [True, False]
}

rf_random = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_distributions=param_distributions,
    n_iter=30,
    cv=5,
    scoring='accuracy',
    random_state=42,
    n_jobs=-1,
    verbose=1
)

rf_random.fit(X_train_processed, y_train)

print(f"\n RandomSearchCV: {rf_random.best_params_}")
print(f"лучшая точность на кросс-валидации: {rf_random.best_score_:.4f}")
```

GridSearchCV

```python
# Сетка сужена на основе RandomSearchCV
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 15, 20, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'max_features': ['sqrt', 'log2']
}

rf_grid = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

rf_grid.fit(X_train_processed, y_train)

print(f"\nGridSearchCV: {rf_grid.best_params_}")
print(f"лучшая точность на кросс-валидации: {rf_grid.best_score_:.4f}")
```

Оценка лучшей модели:

```python
best_rf = rf_grid.best_estimator_
y_pred_best = best_rf.predict(X_test_processed)

print(f"Accuracy лучшей модели на тесте: {accuracy_score(y_test, y_pred_best):.4f}")
evaluate_model(y_pred_best, y_test)

feature_importances = pd.Series(
    best_rf.feature_importances_, index=X_train_processed.columns
).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x=feature_importances.values, y=feature_importances.index, palette='viridis')
plt.title('Важность признаков (Random Forest)')
plt.xlabel('Важность')
plt.tight_layout()
plt.show()
```

Задание 2. Решите задачу из предыдущего пункта используя другие, ранее изученные классификаторы. Сравните их точность предсказания с Random Forest

```python
models = {
    'Random Forest': RandomForestClassifier(**rf_grid.best_params_, random_state=42, n_jobs=-1),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'SVM': SVC(kernel='rbf', random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5)
}

results = {}

for name, model in models.items():
    model.fit(X_train_processed, y_train)
    y_pred = model.predict(X_test_processed)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name:20s} | Accuracy: {acc:.4f}")

plt.figure(figsize=(8, 5))
sns.barplot(x=list(results.keys()), y=list(results.values()), palette='viridis')
plt.ylim(0.7, 1.0)
plt.title('Сравнение точности классификаторов')
plt.ylabel('Accuracy')
plt.xticks(rotation=15)
for i, (name, acc) in enumerate(results.items()):
    plt.text(i, acc + 0.005, f'{acc:.4f}', ha='center', fontsize=10)
plt.tight_layout()
plt.show()
```

Задание 2.1 (Не обязательно). Реализуйте функцию, для взаимодействия с обученной Вами моделью

```python
def predict_survival_interactive(model):
    features_info = {
        'Pclass': ("Класс билета", int, 3),
        'Sex': ("Пол", int, 0),
        'Age': ("Возраст", float, 30.0),
        'SibSp': ("Количество братьев/сестёр/супругов на борту", int, 0),
        'Parch': ("Количество родителей/детей на борту", int, 0),
        'Fare': ("Стоимость билета", float, 30.0),
        'Embarked': ("Порт посадки", int, 2),
    }
    
    user_input = {}
    for feature, (hint, dtype, default) in features_info.items():
        while True:
            try:
                raw = input(f"  {feature} — {hint}: ").strip()
                if raw == "":
                    user_input[feature] = default
                else:
                    user_input[feature] = dtype(raw)
                break
            except ValueError:
                print(f"невалидное значение")
    
    input_df = pd.DataFrame([user_input])
    
    for col in model.feature_names_in_:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[model.feature_names_in_]
    
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]
    
    if prediction == 1:
        print(f"Вывод: пассажир выживет с вероятностью: {probability[1]:.2%}")
    else:
        print(f"Вывод: пассажир погибнет с вероятность: {probability[0]:.2%}")

predict_survival_interactive(best_rf)
```

## Источники

1. [документация scikit-learn](https://scikit-learn.org/stable/modules/ensemble.html#forest) — раздел Random Forest

2. [Kaggle: Titanic - Machine Learning from Disaster](https://www.kaggle.com/c/titanic/data) - датасет

3. [Pandas](https://pandas.pydata.org/docs/user_guide/missing_data.html) — методы обработки пропусков и категориальных признаков

4. [Документация Seaborn](https://seaborn.pydata.org/generated/seaborn.barplot.html) — визуализация матрицы ошибок и важности признаков

5. [Titanic Data Science Solutions (Kaggle Notebook)](https://www.kaggle.com/startupsci/titanic-data-science-solutions) — разбор feature engineering для Titanic
