---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.16.4
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

<!-- #region id="UqqA7Jph8T2o" -->
## Деревья решений

Продолжительность работы: - 4 часа.

Мягкий дедлайн (100 баллов): 11.12.2026

Жесткий дедлайн (50 баллов): 18.12.2026
<!-- #endregion -->

<!-- #region id="9iAZwRjCeAQO" -->
В данной домашней работе требуется реализовать разбиение элементов выборки в вершине дерева.
<!-- #endregion -->

<!-- #region id="7zl0dnOpd3xX" -->
$R$ - множество объектов в разбиваемой вершине, $j$ - номер признака, по которому происходит разбиение, $t$ - порог разбиения.

Критерий ошибки:

$$
Q(R, j, t) = \frac{|R_\ell|}{|R|}H(R_\ell) + \frac{|R_r|}{|R_m|}H(R_r) \to \min_{j, t}
$$

$R_\ell$ - множество объектов в левом поддереве, $R_r$ - множество объектов в правом поддереве.

$H(R)$ - критерий информативности, с помощью которого можно оценить качество распределения целевой переменной среди объектов множества $R$.
<!-- #endregion -->

```python executionInfo={"elapsed": 2409, "status": "ok", "timestamp": 1696944917459, "user": {"displayName": "Sergey Korpachev", "userId": "09181340988160569540"}, "user_tz": -180} id="kHeOJOhD-TVX"
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
```

```python executionInfo={"elapsed": 5, "status": "ok", "timestamp": 1696944604231, "user": {"displayName": "Sergey Korpachev", "userId": "09181340988160569540"}, "user_tz": -180} id="D_kJdSOIKL2Z"
# Загрузим набор данных по недвижимости в Бостоне
data = pd.read_csv('boston_house_prices.csv')
data.head()
```

<!-- #region id="b1KE7WIFKp51" -->
**Описание набора данных:**  

Boston Housing содержит данные, собранные Службой переписи населения США (англ. U.S Census Service), касающиеся недвижимости в районах Бостона. Набор данных состоит из 13 признаков и 506 строк и также предоставляет такую информацию, как уровень преступности (CRIM), ставка налога на недвижимость (TAX), возраст людей, которым принадлежит дом (AGE), соотношение числа учащихся и преподавателей в районе (PTRATIO) и другие. Данный набор данных используется для предсказания следующих целевых переменных: средняя стоимость дома (MEDV) и уровень закиси азота (NOX).

Описание набора данных можно посмотреть здесь: https://www.cs.toronto.edu/~delve/data/boston/bostonDetail.html
<!-- #endregion -->

```python executionInfo={"elapsed": 407, "status": "ok", "timestamp": 1696945050297, "user": {"displayName": "Sergey Korpachev", "userId": "09181340988160569540"}, "user_tz": -180} id="3KLql08wLMKy"
feature_names = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']

X = data[feature_names].assign(target=data['MEDV'])
```

```python executionInfo={"elapsed": 422, "status": "ok", "timestamp": 1696945067442, "user": {"displayName": "Sergey Korpachev", "userId": "09181340988160569540"}, "user_tz": -180} id="QMs9TfkuSme0"
X_train, X_test = train_test_split(X, test_size=0.25, random_state=13)
```

<!-- #region id="hirWI1Vw4Fle" -->
**Задание 1**: 
Реализуйте подсчет критерия ошибки. Для этого реализуйте функции для подсчета значения критерия информативности, а также для разбиения вершины.

Для регрессии с квадратичной ошибкой $H(R)=\frac{1}{|R|}\sum_{i\in R}(y_i-\bar y_R)^2$, где $\bar y_R$ — среднее целевых значений внутри вершины. В обоих весах используем размер родительской вершины $|R|$. В [лекции 12 «Деревья принятия решений»](../../lectures/lecture_12/lecture_12.md) максимизируют уменьшение ошибки $H(R)-Q(R,j,t)$. Для фиксированной вершины это даёт то же разбиение, что и минимизация $Q$ из задания.
<!-- #endregion -->

```python executionInfo={"elapsed": 531, "status": "ok", "timestamp": 1696945074754, "user": {"displayName": "Sergey Korpachev", "userId": "09181340988160569540"}, "user_tz": -180} id="5bGstPZ14Flf"
def H(R):
    """Вычислить критерий информативности для фиксированного набора объектов R.
    Предполагается, что последний столбец содержит целевое значение
    """
    return R.iloc[:, -1].to_numpy().var()


def split_node(R, feature, t):
    """
    Разделить фиксированный набор объектов R по признаку feature с пороговым значением t
    """
    left_mask = R[feature] <= t
    return R.loc[left_mask], R.loc[~left_mask]


def Q(R, feature, t):
    """
    Вычислить функционал качества для заданных параметров разделения
    """
    left, right = split_node(R, feature, t)
    if left.empty or right.empty:
        return np.inf
    return (len(left) * H(left) + len(right) * H(right)) / len(R)
```

<!-- #region id="z5vMn7Yu4Flg" -->
**Задание 2**:
Переберите все возможные разбиения обучающей выборки по одному из признаков и постройте график критерия ошибки в зависимости от значения порога.

На каждом промежутке между соседними различными значениями признака состав узлов постоянен. Берём середину каждого промежутка и строим ступенчатый график. Для первого графика используем `LSTAT`.
<!-- #endregion -->

```python colab={"base_uri": "https://localhost:8080/", "height": 493} executionInfo={"elapsed": 1006, "status": "ok", "timestamp": 1696945092152, "user": {"displayName": "Sergey Korpachev", "userId": "09181340988160569540"}, "user_tz": -180} id="73d0n-Ht4Flh" outputId="0f7492ef-479d-4f66-ac07-e5bd30418269"
def split_scores(R, feature):
    values = np.unique(R[feature])
    thresholds = (values[:-1] + values[1:]) / 2
    scores = [Q(R, feature, threshold) for threshold in thresholds]
    return thresholds, scores


thresholds_lstat, scores_lstat = split_scores(X_train, 'LSTAT')
lstat_min = np.argmin(scores_lstat)
fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
ax.stairs(scores_lstat, np.unique(X_train['LSTAT']), baseline=None)
ax.scatter(thresholds_lstat[lstat_min], scores_lstat[lstat_min], color='tab:red', zorder=3, label='Минимум Q')
ax.set(xlabel='Порог LSTAT', ylabel='Q(t)', title='Ошибка разбиения по LSTAT')
ax.grid(alpha=0.3)
ax.legend()
plt.show()
```

<!-- #region id="cdNVqLH24Flj" -->
**Задание 3**:
Напишите функцию, находящую оптимальное разбиение данной вершины по данному признаку.
<!-- #endregion -->

```python executionInfo={"elapsed": 428, "status": "ok", "timestamp": 1696945125413, "user": {"displayName": "Sergey Korpachev", "userId": "09181340988160569540"}, "user_tz": -180} id="JnK6p2FU4Flk"
def get_optimal_split(R, feature):
    """Вернуть лучший порог и значения Q для всех порогов по возрастанию."""
    thresholds, scores = split_scores(R, feature)
    if not scores:
        return None, scores
    return thresholds[np.argmin(scores)], scores
```

<!-- #region id="WTwCYIgc4Fll" -->
**Задание 4**: 
Для первого разбиения найдите признак, показывающий наилучшее качество. Каков порог разбиения и значение качества? Постройте график критерия ошибки для данного признака в зависимости от значения порога.
<!-- #endregion -->

```python colab={"base_uri": "https://localhost:8080/"} executionInfo={"elapsed": 3139, "status": "ok", "timestamp": 1696945163220, "user": {"displayName": "Sergey Korpachev", "userId": "09181340988160569540"}, "user_tz": -180} id="GUl5daTc4Flo" outputId="23455857-fab8-472f-c760-504b732e147e"
def find_best_split(R, features):
    best_feature, best_threshold, best_error = None, None, np.inf
    for feature in features:
        threshold, scores = get_optimal_split(R, feature)
        if scores:
            error = min(scores)
            if error < best_error:
                best_feature, best_threshold, best_error = feature, threshold, error
    return best_feature, best_threshold, best_error


best_feature, best_threshold, best_error = find_best_split(X_train, feature_names)
_, scores = split_scores(X_train, best_feature)
print(f'Лучшее разбиение: {best_feature} ≤ {best_threshold:.4f}')
print(f'Дисперсия до разбиения: {H(X_train):.4f}')
print(f'Ошибка после разбиения Q: {best_error:.4f}')
print(f'Уменьшение ошибки: {H(X_train) - best_error:.4f}')

fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
ax.stairs(scores, np.unique(X_train[best_feature]), baseline=None)
ax.scatter(best_threshold, best_error, color='tab:red', zorder=3, label='Минимум Q')
ax.set(xlabel=f'Порог {best_feature}', ylabel='Q(t)', title='Ошибка для лучшего признака')
ax.grid(alpha=0.3)
ax.legend()
plt.show()
```

На этой обучающей выборке минимум достигается при `RM ≤ 6,803`. После разбиения взвешенная дисперсия уменьшается с 82,4817 до 46,4261. У `LSTAT` минимум почти такой же, 46,4480 при пороге 9,725.

<!-- #region id="qaSseANG4Flq" -->
**Задание 5**:
 Изобразите разбиение визуально. Для этого постройте диаграмму рассеяния целевой переменной в зависимости от значения входного признака. Далее изобразите вертикальную линию, соответствующую порогу разбиения.
<!-- #endregion -->

```python colab={"base_uri": "https://localhost:8080/", "height": 563} executionInfo={"elapsed": 432, "status": "ok", "timestamp": 1696945203129, "user": {"displayName": "Sergey Korpachev", "userId": "09181340988160569540"}, "user_tz": -180} id="Cjw3cznv8Qn2" outputId="47553417-1bdc-43c5-f6f3-e932dba18b45"
left, right = split_node(X_train, best_feature, best_threshold)
fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
ax.scatter(left[best_feature], left['target'], alpha=0.65, label=f'Левый узел ({len(left)})')
ax.scatter(right[best_feature], right['target'], alpha=0.65, label=f'Правый узел ({len(right)})')
ax.axvline(best_threshold, color='black', linestyle='--', label=f'Порог {best_threshold:.4f}')
ax.set(xlabel=best_feature, ylabel='MEDV, тыс. долларов', title='Первое разбиение обучающей выборки')
ax.legend()
plt.show()

print(f'Среднее MEDV в левом узле: {left["target"].mean():.2f}')
print(f'Среднее MEDV в правом узле: {right["target"].mean():.2f}')
```

**Задание 5**:
Постройте модель обучения с помощью библиотеки модуля [Decision Tree](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html).

```python
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error

model = DecisionTreeRegressor(criterion='squared_error', max_depth=3, random_state=13)
model.fit(X_train[feature_names], X_train['target'])

# Сверяем корень библиотечного дерева с ручным выбором.
root_feature = feature_names[model.tree_.feature[0]]
root_threshold = model.tree_.threshold[0]
assert root_feature == best_feature and np.isclose(root_threshold, best_threshold)

train_predictions = model.predict(X_train[feature_names])
test_predictions = model.predict(X_test[feature_names])
baseline = np.full(len(X_test), X_train['target'].mean())

print(f'RMSE на обучении: {np.sqrt(mean_squared_error(X_train["target"], train_predictions)):.2f}')
print(f'RMSE на тесте: {np.sqrt(mean_squared_error(X_test["target"], test_predictions)):.2f}')
print(f'RMSE постоянного прогноза на тесте: {np.sqrt(mean_squared_error(X_test["target"], baseline)):.2f}')

half_train, _ = train_test_split(X, test_size=0.5, random_state=13)
half_feature, half_threshold, half_error = find_best_split(half_train, feature_names)
print(f'При test_size=0.5: {half_feature} ≤ {half_threshold:.4f}, Q = {half_error:.4f}')

# Для анализа глубины выделим валидацию из обучающей части.
depth_train, validation = train_test_split(X_train, test_size=0.25, random_state=13)
depths = range(1, 21)
train_errors, validation_errors = [], []
for depth in depths:
    tree = DecisionTreeRegressor(criterion='squared_error', max_depth=depth, random_state=13)
    tree.fit(depth_train[feature_names], depth_train['target'])
    train_pred = tree.predict(depth_train[feature_names])
    validation_pred = tree.predict(validation[feature_names])
    train_errors.append(np.sqrt(mean_squared_error(depth_train['target'], train_pred)))
    validation_errors.append(np.sqrt(mean_squared_error(validation['target'], validation_pred)))

min_index = np.argmin(validation_errors)
print(f'Минимум RMSE на валидации: {validation_errors[min_index]:.2f} при глубине {depths[min_index]}')
print(f'При глубине 20: RMSE на обучении {train_errors[-1]:.2f}, на валидации {validation_errors[-1]:.2f}')

fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
ax.plot(depths, train_errors, label='Обучение')
ax.plot(depths, validation_errors, label='Валидация')
ax.set(xlabel='Максимальная глубина', ylabel='RMSE, тыс. долларов', title='Ошибка дерева при разной глубине')
ax.set_xticks([1, 5, 10, 15, 20])
ax.grid(alpha=0.3)
ax.legend()
plt.show()
```

Корневое разбиение дерева совпало с ручным расчётом. В левый узел попало 311 объектов со средним `MEDV` 19,94 тыс. долларов, в правый — 68 объектов со средним 35,59 тыс. долларов. Для модели с `max_depth=3` RMSE составила 3,62 тыс. долларов на обучении и 6,14 тыс. долларов на тесте. Постоянный прогноз средним по обучающей выборке дал на тесте 9,51 тыс. долларов.

На графике зависимости RMSE от глубины при глубине 12 ошибка на валидации минимальна (3,59 тыс. долларов). При глубине 20 ошибка на обучении округлилась до нуля, а на валидации выросла до 3,79 тыс. долларов. Такая картина указывает на переобучение глубокого дерева на этом разбиении. Для диагностики использовали отдельную валидационную часть из обучающей выборки по подходу из [лекции 6](../../lectures/lecture_06/lecture_06.md).

**Ответы на [вопросы для самопроверки](questions.md)**

1. Оба веса относятся к одной родительской вершине. Подстановка $|R|$ вместо $|R_m|$ в правом слагаемом исправляет обозначение. Если $R_m$ обозначает ту же вершину, оптимальный порог остаётся прежним. Размер другой вершины изменил бы вес правой ветви и мог бы изменить минимум.
2. При `criterion='squared_error'` дерево ищет наибольшее уменьшение дисперсии целевой переменной, а прогноз в листе равен среднему. Внутри одной вершины это равносильно минимизации $Q$. От выбора критерия зависят и разбиения, и прогнозы. Например, при `absolute_error` в листе предсказывается медиана.
3. Состав ветвей меняется, когда порог пересекает наблюдаемое значение признака. Между соседними значениями достаточно проверить одну середину. Случайные пороги могут попасть несколько раз в один промежуток и пропустить лучший.
4. У постоянного признака допустимых порогов нет, так как одна ветвь всегда пуста. У бинарного признака с двумя представленными значениями есть одно допустимое разбиение. Для `CHAS` его порог равен 0,5, а график $Q$ содержит одну горизонтальную ступень между 0 и 1.
5. Вершину можно оставить листом, если достигнута максимальная глубина, цели одинаковы, все признаки постоянны или уменьшение ошибки слишком мало. Деление до чистоты обычно создаёт много листьев, запоминает шум и ухудшает прогноз на новых данных. При одинаковых признаках и разных целях полная чистота может быть недостижима.
6. В функции $Q$ сравниваются дисперсии `MEDV` внутри ветвей. `LSTAT` даёт хороший результат, если по разные стороны порога оказываются районы с различающимися ценами и меньшим разбросом цен внутри каждой группы. В этом опыте `RM` дал чуть меньший $Q$. Большой разброс значений самого признака такого улучшения не гарантирует.
7. Для похожей задачи подходят [California Housing](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html) с числовыми признаками и медианной стоимостью жилья и [Ames Housing](https://openml.org/search?type=data&id=43926) с ценами продажи и подробными характеристиками домов. В обоих случаях полезно проверять, как географические и социально-экономические признаки влияют на прогнозы.
8. При `test_size=0.5` в обучении осталось 253 объекта, а порог для `RM` сдвинулся с 6,803 до 7,0835 ($Q=46,1923$). Порог зависит от объектов, оказавшихся в обучении. Если их состав меняется, меняются середины между наблюдаемыми значениями и дисперсии в ветвях.
9. Вручную перебираем пороги в одной вершине, допускаем непустые ветви любого размера и используем фиксированный порядок обхода признаков. `DecisionTreeRegressor` рекурсивно повторяет поиск, учитывает глубину и минимальные размеры узлов, а `random_state` фиксирует порядок рассмотрения признаков, который может повлиять на выбор при равных оценках. Более строгие ограничения отсекают часть порогов или останавливают рост дерева. Здесь критерий одинаков, поэтому корневые разбиения совпали.
10. Без кросс-валидации строим график RMSE на обучении и на отдельной валидационной выборке в зависимости от глубины. Признак переобучения — участок, где ошибка на обучении падает, а на валидации растёт. На одном разбиении этот признак описывает поведение дерева на конкретных данных.
