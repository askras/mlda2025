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

<!-- #region id="rZOA7MoXtA-e" -->
# Кластеризация

**Цель работы:** получение практических навыков использования методов кластеризации.

Продолжительность работы: - 4 часа.

Мягкий дедлайн (100 баллов): 04.12.2026

Жесткий дедлайн (50 баллов): 11.12.2026
<!-- #endregion -->

<!-- #region id="rZOA7MoXtA-e" -->
## Задание 1. Кластеризация исполнителей по жанрам
<!-- #endregion -->

<!-- #region id="kabxpe1rpmPc" -->
В этом задании необходимо кластеризовать исполнителей по жанрам на основе данных о прослушивании.

В файле music_listening.csv по строкам стоят пользователи, а по столбцам - исполнители.

Для каждой пары (пользователь,исполнитель) в таблице стоит число - доля (процент) прослушивания этого исполнителя выбранным пользователем.
<!-- #endregion -->

<!-- #region id="wF3gCvLCtYyv" -->
### Импорт библиотек, загрузка данных
<!-- #endregion -->

```python id="uprlaM05NGvI"
import numpy as np
import pandas as pd
```

```python id="BeE8Io3_uhi3"
ratings = pd.read_csv('music_listening.csv', low_memory=False)
```

```python colab={"base_uri": "https://localhost:8080/", "height": 297} id="ZD0jf_i1Oy5d" outputId="e4f54839-20dc-4c19-a671-e1be5490fad6"
ratings.head()
```

<!-- #region id="pHTPXIEvp_9f" -->
Транспонируем матрицу ratings, чтобы по строкам стояли исполнители.
<!-- #endregion -->

```python id="BfKDPzjoPxKE"
ratings = ratings.T
ratings.head()
```

<!-- #region id="B9tfrtCoqFbQ" -->
Удалите строку под названием `user`.
<!-- #endregion -->

```python id="FNMhITClOeyN"
ratings = ratings.drop(index='user')
ratings.head()
```

<!-- #region id="eKZfzlnMBO-M" -->
Сколько строк осталось в матрице ratings?
<!-- #endregion -->

```python id="eKZfzlnMBO-M"
print('Количество строк:', ratings.shape[0])
```

<!-- #region id="rxxnjpNVqJYN" -->
Заполните пропуски нулями.
<!-- #endregion -->

```python id="iKduzcA2OiFV"
# В исходном CSV часть единичных долей записана с десятичной запятой («1,000»).
ratings = ratings.replace(',', '.', regex=True).astype(float).fillna(0)
print('Количество пропусков:', ratings.isna().sum().sum())
```

<!-- #region id="j3ca2KiJqL9J" -->
Нормализуйте данные при помощи `normalize`.
<!-- #endregion -->

```python id="CVxxov5dqSb2"
from sklearn.preprocessing import normalize

normalized_ratings = normalize(ratings)
normalized_ratings.shape
```

<!-- #region id="Ne6bESslqUXp" -->
Примените KMeans с 5ю кластерами на преобразованной матрице (сделайте fit, а затем вычислите кластеры при помощи predict).
<!-- #endregion -->

```python id="cP13pV-dNo5s"
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

model = KMeans(n_clusters=5, random_state=42, n_init=10)
model.fit(normalized_ratings)
labels = model.predict(normalized_ratings)
print(pd.Series(labels).value_counts().sort_index())
print(f'Коэффициент силуэта: {silhouette_score(normalized_ratings, labels):.4f}')
```

<!-- #region id="uZk0MMMUqiYM" -->
Выведите на экран центры кластеров (центроиды)
<!-- #endregion -->

```python id="6mBQ-C1Bqmm3"
centroids = model.cluster_centers_
display(pd.DataFrame(centroids))
print('Размерность:', centroids.shape)
```

<!-- #region id="9eFLNiA_CRFq" -->
Для каждого кластера найдем топ-10 исполнителей, наиболее близких к центроидам соотвествующего кластера.

Схожесть исполнителей будем считать по косинусной мере (spatial.distance.cosine).
<!-- #endregion -->

<!-- #region id="9eFLNiA_CRFq" -->
Вычислите расстояние между "the beatles" и "coldplay". Ответ округлите до сотых.
<!-- #endregion -->

```python id="oYtgZwSOCiHG"
from scipy import spatial

beatles = normalized_ratings[ratings.index.get_loc('the beatles')]
coldplay = normalized_ratings[ratings.index.get_loc('coldplay')]
distance = spatial.distance.cosine(beatles, coldplay)
print(f'Косинусное расстояние: {distance:.2f}')
```

<!-- #region id="BM3k07IRqnhF" -->
Ниже приведена функция, принимающая на вход:
* np.array points - все точки кластера
* pt - центроид кластера
* K = 10 - число
Функция возвращает K индексов объектов (строк в массиве points), ближайших к центроиду.
<!-- #endregion -->

```python id="8f-Pm9pNBYW2"
def pClosest(points, pt, K=10):
    distances = spatial.distance.cdist(points, pt[None, :], metric='cosine').ravel()
    valid = np.flatnonzero(np.isfinite(distances))
    closest = np.argsort(distances[valid], kind='stable')[:K]
    return valid[closest]
```

<!-- #region id="JPE-V0c9B_AC" -->
Примените функцию pClosest (или придумайте свой подход) и выведите для каждого кластера названия топ-10 исполнителей, ближайших к центроиду.
<!-- #endregion -->

```python id="PX1NO6CJqutV"
for cluster in range(5):
    indices = np.flatnonzero(labels == cluster)
    closest = pClosest(normalized_ratings[indices], centroids[cluster], K=10)
    artists = ratings.index[indices[closest]]
    print(f'Кластер {cluster}: {", ".join(artists)}')
```

<!-- #region id="fk8TRHInqv_j" -->
Проинтерпретируйте результат. Что можно сказать о смысле кластеров?
<!-- #endregion -->

В таблице 1000 исполнителей и 5000 пользователей. Косинусное расстояние
между The Beatles и Coldplay равно 0,90. По исполнителям, ближайшим к центрам,
можно описать группы так.

- Кластер 0 — хип-хоп, например Nas, Jay-Z и Kanye West.
- Кластер 1 — поп-рок и поп-панк, например The Fray, Fall Out Boy и Paramore.
- Кластер 2 — панк-рок и эмо, например Blink-182, Alkaline Trio и Brand New.
- Кластер 3 — преимущественно классический рок, например The Beatles, The Rolling Stones и Led Zeppelin.
- Кластер 4 — инди-рок и инди-поп, например The Shins, Belle and Sebastian и Spoon.

Кластеры отражают сходство профилей прослушивания. Поэтому рядом с
исполнителями классического рока в кластере 3 оказался джазовый музыкант
Miles Davis. Коэффициент силуэта равен 0,0066. Близкое к нулю значение
указывает на слабую разделимость групп по профилям прослушивания.
Для проверки совпадения с жанрами нужна разметка.

<!-- #region id="INk3CCWLa-ZJ" -->
## Задание 2. Сравнение алгоритмов кластеризации

Попробуйте разные методы для поиска кластеров.
Не забудьте измерить время работы работы каждого метода.
<!-- #endregion -->

```python colab={"base_uri": "https://localhost:8080/", "height": 447} id="4fgkK-YubAzW" outputId="defcf8f5-78f8-44d5-ec81-900e7621d79f"
from matplotlib import pyplot as plt
from sklearn.datasets import make_moons

data = make_moons(n_samples=100, noise=0.1, random_state=42)
X = data[0]
y = data[1]

plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis')
plt.title('Исходные данные')
plt.show()
```

Для оценки разбиений используем Adjusted Rand Index (ARI) из лекции
[«Кластеризация»](../../lectures/lecture_11/lecture_11.md).
Значение 1 означает совпадение с эталоном с точностью до перестановки меток.
Значение около 0 соответствует случайному разбиению. Эталонные метки
используем для подсчёта ARI после кластеризации. При равном ARI выбираем
первую конфигурацию в порядке перебора. Время одного вызова `fit_predict`
и время полного перебора измеряем отдельно.

```python
from time import perf_counter
from sklearn.metrics import adjusted_rand_score

results = []

def evaluate(estimator):
    start = perf_counter()
    predicted = estimator.fit_predict(X)
    elapsed = perf_counter() - start
    return predicted, adjusted_rand_score(y, predicted), elapsed

def show_clusters(predicted, title):
    plt.figure(figsize=(6, 4))
    plt.scatter(X[:, 0], X[:, 1], c=predicted, cmap='viridis')
    plt.title(title)
    plt.show()

def record(method, params, predicted, score, elapsed, search_time):
    results.append({
        'Метод': method, 'Параметры': params, 'ARI': score,
        'Время, мс': elapsed * 1000, 'Подбор, мс': search_time * 1000,
        'Кластеры': len(set(predicted) - {-1}),
        'Шум': int(np.sum(predicted == -1))
    })
    print(f'{method}: {params}; ARI={score:.4f}; время={elapsed * 1000:.3f} мс')
    show_clusters(predicted, method)
```

<!-- #region id="E8Aj-5rMbv19" -->
### KMeans.

Попробуйте найти кластеры при помощи KMeans
<!-- #endregion -->

```python id="rcZyFe8KbPze"
pred_kmeans, ari_kmeans, time_kmeans = evaluate(
    KMeans(n_clusters=2, random_state=42, n_init=10)
)
record('KMeans', 'n_clusters=2', pred_kmeans, ari_kmeans, time_kmeans, 0)
```

<!-- #region id="KQCV8we8b1OD" -->
### DBSCAN

Подберите $\varepsilon$ и min_samples в DBSCAN, чтобы наилучшим образом найти кластеры.
Ищите гиперпараметры из диапазонов:
* eps in [0.05, 0.1, 0.2, 0.28, 0.3, 0.32]
* min_samples in [4, 5, 6, 7]
<!-- #endregion -->

```python id="XVFoaJqtb6z9"
from sklearn.cluster import DBSCAN

best_dbscan = None
trials_dbscan = []
start_search = perf_counter()
for eps in [0.05, 0.1, 0.2, 0.28, 0.3, 0.32]:
    for min_samples in [4, 5, 6, 7]:
        pred, score, elapsed = evaluate(DBSCAN(eps=eps, min_samples=min_samples))
        trials_dbscan.append({'eps': eps, 'min_samples': min_samples, 'ARI': score,
                              'Время, мс': elapsed * 1000})
        if best_dbscan is None or score > best_dbscan[0]:
            best_dbscan = (score, elapsed, pred, eps, min_samples)
search_dbscan = perf_counter() - start_search

ari_dbscan, time_dbscan, pred_dbscan, best_eps, best_min_samples = best_dbscan
display(pd.DataFrame(trials_dbscan).sort_values('ARI', ascending=False, kind='stable').round(4))
record('DBSCAN', f'eps={best_eps}, min_samples={best_min_samples}',
       pred_dbscan, ari_dbscan, time_dbscan, search_dbscan)
```

<!-- #region id="gVT2XXpXb7iY" -->
### Иерархическая кластеризация

Используйте иерархическую кластеризацию для поиска кластеров.
Задайте в методе 2 кластера.
Подберите гиперпараметр linkage из списка ['ward', 'complete', 'average', 'single'], дающий наилучший результат.
<!-- #endregion -->

```python id="o1K8jDR7b_BW"
from sklearn.cluster import AgglomerativeClustering

best_hier = None
trials_hier = []
start_search = perf_counter()
for linkage in ['ward', 'complete', 'average', 'single']:
    pred, score, elapsed = evaluate(
        AgglomerativeClustering(n_clusters=2, linkage=linkage)
    )
    trials_hier.append({'linkage': linkage, 'ARI': score, 'Время, мс': elapsed * 1000})
    if best_hier is None or score > best_hier[0]:
        best_hier = (score, elapsed, pred, linkage)
search_hier = perf_counter() - start_search

ari_hier, time_hier, pred_hier, best_linkage = best_hier
display(pd.DataFrame(trials_hier).sort_values('ARI', ascending=False, kind='stable').round(4))
record('AgglomerativeClustering', f'linkage={best_linkage}',
       pred_hier, ari_hier, time_hier, search_hier)
```

<!-- #region id="JpBvTJi1b_16" -->
## Спектральная кластеризация

Попробуйте найти кластеры при помощи спектральной кластеризации.
Задайте 2 кластера, affinity='nearest_neighbors'.
Подберите гиперпараметр n_neighbors из диапазона [1,2,...,19], чтобы добиться наилучшего результата.
<!-- #endregion -->

```python id="XqAacOmXcCPv"
from sklearn.cluster import SpectralClustering
import warnings

best_spectral = None
trials_spectral = []
start_search = perf_counter()
for n_neighbors in range(1, 20):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        pred, score, elapsed = evaluate(SpectralClustering(
            n_clusters=2, affinity='nearest_neighbors',
            n_neighbors=n_neighbors, random_state=42
        ))
    disconnected = any('not fully connected' in str(w.message) for w in caught)
    trials_spectral.append({'n_neighbors': n_neighbors, 'ARI': score,
                            'Время, мс': elapsed * 1000,
                            'Несвязный граф': disconnected})
    if best_spectral is None or score > best_spectral[0]:
        best_spectral = (score, elapsed, pred, n_neighbors)
search_spectral = perf_counter() - start_search

ari_spectral, time_spectral, pred_spectral, best_neighbors = best_spectral
display(pd.DataFrame(trials_spectral).sort_values('ARI', ascending=False, kind='stable').round(4))
record('SpectralClustering', f'n_neighbors={best_neighbors}',
       pred_spectral, ari_spectral, time_spectral, search_spectral)
```

<!-- #region id="7e-_7M4PcID8" -->
## Выводы

Сделайте выводы: какой метод сработал лучше других? какой метод сработал быстрее? есть ли метод, наилучший и по качеству, и по времени одновременно?
<!-- #endregion -->

Для сравнения быстродействия повторно запустим каждый метод с выбранными
параметрами 20 раз и возьмём медиану времени обучения и получения меток.
В это время не входят перебор параметров и визуализация.

```python
from sklearn.base import clone

estimators = {
    'KMeans': KMeans(n_clusters=2, random_state=42, n_init=10),
    'DBSCAN': DBSCAN(eps=best_eps, min_samples=best_min_samples),
    'AgglomerativeClustering': AgglomerativeClustering(n_clusters=2, linkage=best_linkage),
    'SpectralClustering': SpectralClustering(n_clusters=2, affinity='nearest_neighbors',
                                            n_neighbors=best_neighbors, random_state=42)
}
summary = pd.DataFrame(results)
median_times = {}
for name, estimator in estimators.items():
    times = []
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Graph is not fully connected.*')
        for _ in range(20):
            fresh = clone(estimator)
            start = perf_counter()
            fresh.fit_predict(X)
            times.append((perf_counter() - start) * 1000)
    median_times[name] = np.median(times)
summary['Медиана, мс'] = summary['Метод'].map(median_times)
display(summary.round(4))
```

```python
best_quality = summary['ARI'].max()
best_methods = summary.loc[np.isclose(summary['ARI'], best_quality), 'Метод'].tolist()
fastest = summary.loc[summary['Медиана, мс'].idxmin(), 'Метод']
print(f'Лучшее качество (ARI={best_quality:.4f}): {", ".join(best_methods)}')
print(f'Самый быстрый метод: {fastest}')
if fastest in best_methods:
    print(f'{fastest} одновременно входит в число лучших по качеству и является самым быстрым.')
else:
    print('Метода, одновременно лучшего по обоим показателям, в этом эксперименте нет.')
```

DBSCAN при `eps=0.28` и `min_samples=4` или `5` и агломеративный метод
при `linkage='single'` полностью восстановили оба полумесяца (ARI = 1).
DBSCAN в этих конфигурациях не пометил ни одной точки как шум.
Спектральный метод с `n_neighbors=5` дал ARI = 0,9600. При 1–4 соседях
граф был несвязным, и качество оказалось ниже. У KMeans ARI = 0,2424.
Он группирует точки вокруг центров и плохо разделяет изогнутые полумесяцы.

В контрольном запуске агломеративный метод с `linkage='single'` был самым
быстрым (медиана 0,90 мс за 20 запусков) и разделил первое место по качеству
с DBSCAN.
Время пересчитывается при каждом запуске и зависит от среды выполнения.
