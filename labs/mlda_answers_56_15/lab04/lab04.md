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

ЛР№4 "Метод наименьших квадратов (Least squares approximation)". Вариант 15

```python
x = [1, 2, 3, 4, 5, 6]
y = [2.0, 0.68, 0.44, 0.24, 0.12, 0.14]
n = len(x)
```

* Нахождение аппроксимизирующей функции в виде:


    1. линейной функции y = ax + b:

```python
def spow(xs, p):
    s = 0.0
    for i in range(len(xs)):
        s = s + xs[i] ** p
    return s

def sxy(xs, ys):
    s = 0.0
    for i in range(len(xs)):
        s = s + xs[i] * ys[i]
    return s

Sx  = sum(x)
Sy  = sum(y)
Sxx = spow(x, 2)
Sxy = sxy(x, y)

D  = n * Sxx - Sx * Sx
Da = n * Sxy - Sx * Sy
Db = Sxx * Sy - Sx * Sxy

a1 = round(Da / D, 2)
b1 = round(Db / D, 2)

print(f"y = {a1:.2f}*x + {b1:.2f}")
```

    2. степенной функции y = β ⋅ x^a:

```python
import math 

X = []
Y = []
for i in range(n):
    X.append(math.log(x[i]))
    Y.append(math.log(y[i]))

SX  = sum(X)
SY  = sum(Y)
SXX = spow(X, 2)
SXY = sxy(X, Y)

D  = n * SXX - SX * SX
Da = n * SXY - SX * SY
Db = SXX * SY - SX * SXY

b2 = Db / D

a2 = round(Da / D, 2)
beta2 = round(math.exp(b2), 2)

print(f"y = {beta2:.2f} * x^({a2:.2f})")
```

    3. показательной функции y = β ⋅ e^ax:

```python
Y = []
for i in range(n):
    Y.append(math.log(y[i]))

Sx  = sum(x)
SY  = sum(Y)
Sxx = spow(x, 2)
SxY = sxy(x, Y)

D  = n * Sxx - Sx * Sx
Da = n * SxY - Sx * SY
Db = Sxx * SY - Sx * SxY

b3 = Db / D
a3 = round(Da / D, 2)
beta3 = round(math.exp(b3), 2)

print(f"y = {beta3:.2f} * exp({a3:.2f}*x)")
```

    4. квадратичной функции y = a b^2 + bx + c:

```python
Sx  = sum(x)
Sx2 = spow(x, 2)
Sx3 = spow(x, 3)
Sx4 = spow(x, 4)
Sy  = sum(y)
Sxy = sxy(x, y)

Sx2y = 0.0
for i in range(n):
    Sx2y = Sx2y + (x[i] ** 2) * y[i]

D = (Sx4 * (Sx2 * n - Sx * Sx)
     - Sx3 * (Sx3 * n - Sx * Sx2)
     + Sx2 * (Sx3 * Sx - Sx2 * Sx2))

Da = (Sx2y * (Sx2 * n - Sx * Sx)
      - Sx3  * (Sxy * n - Sx * Sy)
      + Sx2  * (Sxy * Sx - Sx2 * Sy))

Db = (Sx4 * (Sxy * n - Sx * Sy)
      - Sx2y * (Sx3 * n - Sx * Sx2)
      + Sx2 * (Sx3 * Sy - Sxy * Sx2))

Dc = (Sx4 * (Sx2 * Sy - Sx * Sxy)
      - Sx3 * (Sx3 * Sy - Sxy * Sx2)
      + Sx2y * (Sx3 * Sx - Sx2 * Sx2))

a4 = round(Da / D, 2)
b4 = round(Db / D, 2)
c4 = round(Dc / D, 2)

print(f"y = {a4:.2f}*x^2 + {b4:.2f}*x + {c4:.2f}")
```

* Построение в плоскости xOy графиков полученных функций, нанесение экспериментальных точек:

```python
import matplotlib.pyplot as plt
import numpy as np

xs = np.linspace(1, 6, 200)

ys1 = a1 * xs + b1
ys2 = beta2 * xs ** a2
ys3 = beta3 * np.exp(a3 * xs)
ys4 = a4 * xs ** 2 + b4 * xs + c4

plt.figure(figsize=(8, 5))
plt.scatter(x, y, color="black", label="экспериментальные точки")
plt.plot(xs, ys1, label="линейная")
plt.plot(xs, ys2, label="степенная")
plt.plot(xs, ys3, label="показательная")
plt.plot(xs, ys4, label="квадратичная")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.legend()
plt.show()
```

* Сравнение полученных результатов:

```python
y1 = []
y2 = []
y3 = []
y4 = []

for i in range(n):
    xi = x[i]
    y1.append(a1 * xi + b1)
    y2.append(beta2 * (xi ** a2))
    y3.append(beta3 * math.exp(a3 * xi))
    y4.append(a4 * xi ** 2 + b4 * xi + c4)

print(f"x: {x}")
print(f"y: {y}")

print(f"y1: {[round(v, 4) for v in y1]}")
print(f"y2: {[round(v, 4) for v in y2]}")
print(f"y3: {[round(v, 4) for v in y3]}")
print(f"y4: {[round(v, 4) for v in y4]}")

```

Суммарные погрешности:

```python
L1 = 0.0
L2 = 0.0
L3 = 0.0
L4 = 0.0

for i in range(n):
    L1 = L1 + (y1[i] - y[i]) ** 2
    L2 = L2 + (y2[i] - y[i]) ** 2
    L3 = L3 + (y3[i] - y[i]) ** 2
    L4 = L4 + (y4[i] - y[i]) ** 2
    
print(f"линейная = {L1:.4f}")
print(f"степенная = {L2:.4f}")
print(f"показательная = {L3:.4f}")
print(f"квадратичная = {L4:.4f}")

Ls = [L1, L2, L3, L4]
names = ["линейная", "степенная", "показательная", "квадратичная"]

best = 0
for i in range(1, 4):
    if Ls[i] < Ls[best]:
        best = i
```

Вывод:

```python
if best == 0:
    print(f"y = {a1:.2f}*x + {b1:.2f}")
elif best == 1:
    print(f"y = {beta2:.2f} * x^({a2:.2f})")
elif best == 2:
    print(f"y = {beta3:.2f} * exp({a3:.2f}*x)")
else:
    print(f"y = {a4:.2f}*x^2 + {b4:.2f}*x + {c4:.2f}")

print(names[best])
```

<!-- #region jp-MarkdownHeadingCollapsed=true -->
**Источники:**

1) <https://habr.com/ru/articles/672540/> - Метод наименьших квадратов 
2) <https://mathcracker.com/ru/%D0%9A%D1%80%D0%B0%D0%BC%D0%B5%D1%80%D1%81-%D0%BF%D1%80%D0%B0%D0%B2%D0%B8%D1%82)> - Правило Крамера
3) <https://gitverse.ru/blog/articles/development/564-linejnaya-regressiya-v-python> - Линейная регрессия
4) <https://matplotlib.org/stable/>- документация Matplotlib
5) <https://matplotlib.org/stable/gallery/shapes_and_collections/scatter.html> - Matplotlib: примеры графиков (scatter plot)
<!-- #endregion -->
