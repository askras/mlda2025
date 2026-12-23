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

ЛР№2 "Пакет Matplotlib"

```python
import numpy as np
import matplotlib.pyplot as plt
```

Задание №1

```python
mju = np.array([1.0, 1.0])
sigma = 1.0
n = 100

points = np.random.normal(mju, sigma, size=(n, 2))

distances = np.linalg.norm(points - mju, axis=1)
r99 = np.percentile(distances, 99)
r3s = 3.0 * sigma

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(points[:, 0], points[:, 1], alpha=0.5, label='точки')
ax.scatter(mju[0], mju[1], color='red', s=80, zorder=5, label=' μ ')

theta = np.linspace(0, 2 * np.pi, 200)

for r, color, label in [(r99, 'green', '99% точек'),
                        (r3s, 'orange', '3 σ ')]:
    x = mju[0] + r * np.cos(theta)
    y = mju[1] + r * np.sin(theta)
    ax.plot(x, y, color=color, label=label)

ax.set_aspect('equal')
ax.legend()
plt.show()
```

Задание №2

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for i, ax in enumerate(axes):
    data = points[:, i]
    ax.hist(data, bins=10, density=True, alpha=0.5,
            color='steelblue')

    kde = gaussian_kde(data)
    xs = np.linspace(data.min(), data.max(), 200)
    ax.plot(xs, kde(xs), color='red', lw=2, label='плотность')

    ax.set_xlabel('значение')
    ax.set_ylabel('плотность')
    ax.legend()

plt.tight_layout()
plt.show()
```

Задание №3

```python
from sklearn.datasets import load_iris
from matplotlib.colors import LinearSegmentedColormap

iris = load_iris()
X = iris.data
names = [f'{iris.target_names[t]}-{i}' for i, t in enumerate(iris.target)]

corr = np.corrcoef(X)

cmap = LinearSegmentedColormap.from_list(
    'rwg', ['red', 'white', 'green']
)

fig, ax = plt.subplots(figsize=(16, 16))
im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)

ax.set_xticks(np.arange(len(names)))
ax.set_yticks(np.arange(len(names)))
ax.set_xticklabels(names, rotation=90, fontsize=6)
ax.set_yticklabels(names, fontsize=6)

ax.set_title('Корреляции между объектами в sklearn')

fig.colorbar(im, ax=ax, shrink=0.8)
plt.tight_layout()
plt.show()
```

С исправленными осями:

```python
from sklearn.datasets import load_iris
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
import matplotlib.pyplot as plt

iris = load_iris()
X = iris.data
corr = np.corrcoef(X)

cmap = LinearSegmentedColormap.from_list('rwg', ['red', 'white', 'green'])

fig, ax = plt.subplots(figsize=(14, 14))
im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)

boundaries = [0, 50, 100]
labels = [iris.target_names[iris.target[b]] for b in boundaries]

ax.set_xticks(boundaries)
ax.set_yticks(boundaries)
ax.set_xticklabels(labels, rotation=45, fontsize=14, ha='right')
ax.set_yticklabels(labels, fontsize=14)

species_colors = ['tab:blue', 'tab:orange', 'tab:green']
for i, color in enumerate(species_colors):
    ax.add_patch(Rectangle((-3, i * 50), 2, 50, color=color,
                           clip_on=False, transform=ax.transData))
    ax.add_patch(Rectangle((i * 50, 150), 50, 2, color=color,
                           clip_on=False, transform=ax.transData))

ax.set_title('Корреляции между объектами (Iris)', fontsize=16)
fig.colorbar(im, ax=ax, shrink=0.8)
plt.tight_layout()
plt.show()
```

Задание №4

```python
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from matplotlib.colors import LinearSegmentedColormap

iris = load_iris()
X = iris.data
corr = np.corrcoef(X)

cmap = LinearSegmentedColormap.from_list('rwg', ['red', 'white', 'green'])

plt.figure(figsize=(16, 16))
sns.heatmap(
    corr,
    cmap=cmap,
    vmin=-1, vmax=1,    
    center=0,          
    square=True, 
    cbar_kws={'shrink': 0.8}
)

plt.title('Корреляции между объектами в seaborn')
plt.tight_layout()
plt.show()
```

Ссылки на материалы:
1. https://habr.com/ru/companies/ruvds/articles/682462/ & https://thecode.media/biblioteka-matplotlib/ - Введение в Matplotlib
2. https://studfile.net/preview/3795082/page:2/ - таблица квантилей
3. https://dzen.ru/a/Y2alU9spxGPY0iyY - KDE в ML
4. https://habr.com/ru/companies/nexign/articles/334738/ - Машинное обучение по Ирису
5. https://www.tutorialspoint.com/article/how-to-create-a-seaborn-correlation-heatmap-in-python - Гайд по построению тепловых карт
