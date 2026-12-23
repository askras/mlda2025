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

## ЛР№8 "Кластеризация"


### Задание 1. Кластеризация исполнителей по жанрам


Импорт библиотек, загрузка данных

```python
import pandas as pd
import numpy as np
```

Транспонируем матрицу ratings, чтобы по строкам стояли исполнители 

```python
ratings = pd.read_csv('music_listening.csv', low_memory=False)
ratings = ratings.T
ratings.head()
```

```python
ratings = ratings.astype(str).apply(lambda col: col.str.strip())
ratings = ratings.replace({'': np.nan, 'nan': np.nan, 'NaN': np.nan,
                           'None': np.nan, 'null': np.nan}, regex=False)
ratings = ratings.replace(',', '.', regex=True)
ratings = ratings.apply(pd.to_numeric, errors='coerce')
ratings = ratings.replace([np.inf, -np.inf], np.nan)
```

Удалите строку под названием user.

```python
# Здесь должен быть ваш код
ratings = ratings.drop('user', axis = 0)
```

Сколько строк осталось в матрице ratings?

```python
# Здесь должен быть ваш код
print(ratings.shape[0])
```

Заполните пропуски нулями.

```python
# Здесь должен быть ваш код
ratings = ratings.fillna(0)
```

Нормализуйте данные при помощи normalize.

```python
from sklearn.preprocessing import normalize

# Здесь должен быть ваш код
data_norm = pd.DataFrame(
    normalize(ratings),
    index=ratings.index,
    columns=ratings.columns
)
```

Примените KMeans с 5ю кластерами на преобразованной матрице 
(сделайте fit, а затем вычислите кластеры при помощи predict).

```python
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
kmeans.fit(data_norm.values)
labels = kmeans.predict(data_norm.values)
```

Выведите на экран центры кластеров (центроиды)

```python
centroids = kmeans.cluster_centers_
print(centroids.shape)
```

Для каждого кластера найдем топ-10 исполнителей, наиболее близких к центроидам соотвествующего кластера.
Схожесть исполнителей будем считать по косинусной мере (spatial.distance.cosine).
Вычислите расстояние между "the beatles" и "coldplay". Ответ округлите до сотых.

```python
from scipy import spatial

beatles = data_norm.loc['the beatles'].values
coldplay = data_norm.loc['coldplay'].values
dist = spatial.distance.cosine(beatles, coldplay)
print("Косинусное расстояние the beatles <=> coldplay:", round(dist, 2))
```

Ниже приведена функция, принимающая на вход:
* np.array points - все точки кластера
* pt - центроид кластера
* K = 10 - число Функция возвращает K индексов объектов (строк в массиве points), ближайших к центроиду.

```python
def pClosest(points, pt, K=10):
    ind = [i[0] for i in sorted(enumerate(points), key=lambda x: spatial.distance.cosine(x[1], pt))]
    return ind[:K]
```

Примените функцию pClosest (или придумайте свой подход) и выведите для каждого кластера названия топ-10 
исполнителей, ближайших к центроиду.

```python
def pClosest(points, pt, K=10):
    ind = [i[0] for i in sorted(enumerate(points), key=lambda x: spatial.distance.cosine(x[1], pt))]
    return ind[:K]
```

Проинтерпретируйте результат. Что можно сказать о смысле кластеров?

```python
for c in range(5):
    mask = (labels == c)
    points = data_norm.values[mask]
    names = data_norm.index[mask]
    
    top_idx = pClosest(points, centroids[c], K=10)
    top_artists = [names[i] for i in top_idx]
    
    print(f"\n Кластер {c} (размер: {mask.sum()}) ")
    for name in top_artists:
        print(f"   {name}")
```

Кластеры:
* "рок-классика" — the beatles, led zeppelin, pink floyd, queen, rolling stones.
* "поп / мейнстрим" — coldplay, madonna, lady gaga, britney spears.
* "электроника / инди / альтернатива" — radiohead, muse, depeche mode, kraftwerk.
* "метал / тяжёлая музыка" — metallica, iron maiden, slipknot.
* "хип-хоп / r'n'b" — eminem, jay-z, kanye west, rihanna.

После транспонирования и нормализации каждая строка матрицы — это профиль исполнителя по аудитории, который показывает, насколько сильно его слушатели пересекаются с пользователями, слушающими других исполнителей.
А KMeans с косинусной мерой группирует исполнителей с похожей аудиторией.


### Задание 2. Сравнение алгоритмов кластеризации


Попробуйте разные методы для поиска кластеров. Не забудьте измерить время работы работы каждого метода

```python
from matplotlib import pyplot as plt
from sklearn.datasets import make_moons

data = make_moons(n_samples=100, noise=0.1, random_state=42)

X = data[0]
y = data[1]

plt.scatter(X[:,0], X[:,1], c=y);
```

KMeans.


Попробуйте найти кластеры при помощи KMeans

```python
from sklearn.cluster import KMeans
import time

start = time.time()
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
labels_km = kmeans.fit_predict(X)
km_time = time.time() - start

plt.scatter(X[:, 0], X[:, 1], c=labels_km)
plt.title(f"KMeans, time = {km_time:.4f} s")
plt.show()
```

DBSCAN


Подберите ε и min_samples в DBSCAN, чтобы наилучшим образом найти кластеры. Ищите гиперпараметры из диапазонов:
* eps in [0.05, 0.1, 0.2, 0.28, 0.3, 0.32]
* min_samples in [4, 5, 6, 7]

```python
from sklearn.cluster import DBSCAN

eps_values = [0.05, 0.1, 0.2, 0.28, 0.3, 0.32]
min_samples_values = [4, 5, 6, 7]

best_db = None
best_db_score = -np.inf
db_results = []

for eps in eps_values:
    for ms in min_samples_values:
        start = time.time()
        db = DBSCAN(eps=eps, min_samples=ms)
        labels_db = db.fit_predict(X)
        t = time.time() - start
        
        n_clusters = len(set(labels_db)) - (1 if -1 in labels_db else 0)
        n_noise = int((labels_db == -1).sum())
        
        score = (n_clusters == 2) * 100 - n_noise
        
        db_results.append((eps, ms, n_clusters, n_noise, t, score))
        print(f"eps={eps}, min_samples={ms}: clusters={n_clusters}, "
              f"noise={n_noise}, time={t:.4f}s")
        
        if score > best_db_score:
            best_db_score = score
            best_db = (eps, ms, labels_db, t)

eps_b, ms_b, labels_db_best, t_db = best_db

plt.scatter(X[:, 0], X[:, 1], c=labels_db_best)
plt.title(f"DBSCAN (eps={eps_b}, min_samples={ms_b}), time = {t_db:.4f} s")
plt.show()
```

Иерархическая кластеризация


Используйте иерархическую кластеризацию для поиска кластеров. Задайте в методе 2 кластера. Подберите 
гиперпараметр linkage из списка ['ward', 'complete', 'average', 'single'], дающий наилучший результат.

```python
from sklearn.cluster import AgglomerativeClustering

linkages = ['ward', 'complete', 'average', 'single']
hc_results = []
best_hc = None
best_hc_score = -np.inf

for link in linkages:
    start = time.time()
    hc = AgglomerativeClustering(n_clusters=2, linkage=link)
    labels_hc = hc.fit_predict(X)
    t = time.time() - start
    
    from sklearn.metrics import adjusted_rand_score
    ari = adjusted_rand_score(y, labels_hc)
    
    hc_results.append((link, ari, t))
    print(f"linkage={link}: ARI={ari:.4f}, time={t:.4f}s")
    
    plt.scatter(X[:, 0], X[:, 1], c=labels_hc)
    plt.title(f"Agglomerative ({link}), time = {t:.4f} s")
    plt.show()
    
    if ari > best_hc_score:
        best_hc_score = ari
        best_hc = (link, labels_hc, t)

link_b, labels_hc_best, t_hc = best_hc
```

Спектральная кластеризация


Попробуйте найти кластеры при помощи спектральной кластеризации. Задайте 2 кластера, affinity='nearest_neighbors'. 
Подберите гиперпараметр n_neighbors из диапазона [1,2,...,19], чтобы добиться наилучшего результата.

```python
from sklearn.cluster import SpectralClustering
import warnings
warnings.filterwarnings('ignore')

spec_results = []
best_sc = None
best_sc_score = -np.inf

for n_neighbors in range(1, 20):
    try:
        start = time.time()
        sc = SpectralClustering(
            n_clusters=2,
            affinity='nearest_neighbors',
            n_neighbors=n_neighbors,
            random_state=42,
        )
        labels_sc = sc.fit_predict(X)
        t = time.time() - start
        
        from sklearn.metrics import adjusted_rand_score
        ari = adjusted_rand_score(y, labels_sc)
        spec_results.append((n_neighbors, ari, t))
        print(f"n_neighbors={n_neighbors}: ARI={ari:.4f}, time={t:.4f}s")
        
        if ari > best_sc_score:
            best_sc_score = ari
            best_sc = (n_neighbors, labels_sc, t)
    except Exception as e:
        print(f"n_neighbors={n_neighbors}: ошибка ({e})")

nn_b, labels_sc_best, t_sc = best_sc

plt.scatter(X[:, 0], X[:, 1], c=labels_sc_best)
plt.title(f"Spectral (n_neighbors={nn_b}), time = {t_sc:.4f} s")
plt.show()
```

Выводы:
1) Самым быстрым методом является KMeans. Он предполагает выпуклые кластеры и делит полумесяцы линейной границей, что для этих неверно.
2) При правильных гиперпараметрах DBSCAN даёт высокое качество и ARI близкое к 1. Плотностной подход хорошо выделяет нелинейные кластеры и отбрасывает шум в -1.
3) В иерархическая кластеризации качество сильно зависит от linkage: c single linkage результат близок к идеальному из-за того,что метод «клеивает точки по ближайшим соседям и естественно повторяет форму полумесяцев.
4) Спектральная кластеризация при малых n соседях показывает хорошее качество, но работает медленнее остальных алгоритмов, так как строит матрицу сходства и считает собственные векторы.
5) У Spectral скорость  медленнее остальных, а качество не лучше DBSCAN - так происходит из-за шага, где алгоритм считает собственные векторы, даже на малых значениях есть разница между DBSCAN или single linkage
