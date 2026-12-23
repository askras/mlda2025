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

ЛР №1 "Пакет NumPy"


Задание №1

```python
import numpy as np

score = 0

def max_after_zero(x: np.array) -> int:
    """
    Найти максимальный элемент массива среди элементов, которым предшествует ноль.

    Вход: np.array([0, 2, 0, 3])
    Выход: 3
    """
    mask = (x[:-1] == 0)

    after_zero = x[1:][mask]
    return int(np.max(after_zero))


x = np.array([0, 1, 12, 0, 6, 0, 10, 0])
assert max_after_zero(x) == 10, 'Тест не пройден'

x = np.array([0, 3, 2, 0, 8, 0, 1, 10])
assert max_after_zero(x) == 8, 'Тест не пройден'

print("Выполнено")
score += 1
```

Задание №2

```python
def block_matrix(block: np.array) -> np.array:
    """
    Построить блочную матрицу из четырёх блоков.

    Вход: np.array([[1, 2], [3, 4]])
    Выход: np.array([[1, 2, 1, 2],
                     [3, 4, 3, 4],
                     [1, 2, 1, 2],
                     [3, 4, 3, 4]])
    """  
    # return np.block([[block, block], 
    #                  [block, block]])
    return np.tile(block, (2,2))

block = np.array([[1, 3, 3], [7, 0, 0]])
assert np.allclose(
    block_matrix(block),
    np.array([[1, 3, 3, 1, 3, 3],
              [7, 0, 0, 7, 0, 0],
              [1, 3, 3, 1, 3, 3],
              [7, 0, 0, 7, 0, 0]])
), 'Тест не пройден'

print("Выполнено")
score += 1
```

Задание №3

```python
def diag_prod(matrix: np.array) -> int:
    """
    Вычислить произведение всех ненулевых диагональных элементов квадратной матрицы.

    Вход: np.array([[3, 5, 1, 4],
                    [6, 2, 7, 9],
                    [3, 6, 0, 8],
                    [1, 3, 4, 6]])
    Выход: 36
    """
    
    # n = matrix.shape[0]
    # idx = np.arange(n)

    # diag = matrix[idx, idx]
    # nozero_diag = diag[diag != 0]
    # return np.prod(nozero_diag)
    
    diag = np.diag(matrix)

    
    nozero_diag = diag[diag != 0]
    return int(np.prod(nozero_diag))


matrix = np.array([[0, 1, 2, 3],
                   [4, 5, 6, 7],
                   [8, 9, 10, 11],
                   [12, 13, 14, 15]])
assert diag_prod(matrix) == 750, 'Тест не пройден'

print("Выполнено")
score += 1
```

Задание №4

```python
class StandardScaler:
    """
    Класс реализует StandardScaler из библиотеки sklearn.

    Метод fit вычисляет среднее (mean_) и дисперсию (var_) для каждого признака (столбца).
    Метод transform нормализует матрицу: (X - mean_) / sqrt(var_).
    """

    def fit(self, X: np.array) -> None:
        self.mean_ = np.mean(X, axis=0)
        self.var_ = np.var(X, axis=0)

    def transform(self, X: np.array) -> np.array:
        return (X - self.mean_) / np.sqrt(self.var_)


matrix = np.array([[1, 4, 4200], [0, 10, 5000], [1, 2, 1000]])

scaler = StandardScaler()
scaler.fit(matrix)

assert np.allclose(
    scaler.mean_,
    np.array([0.66667, 5.3333, 3400])
), 'Тест не пройден. Некорректное значение scaler.mean_'

assert np.allclose(
    scaler.var_,
    np.array([0.22222, 11.5556, 2986666.67])
), 'Тест не пройден. Некорректное значение scaler.var_'

assert np.allclose(
    scaler.transform(matrix),
    np.array([[ 0.7071, -0.39223,  0.46291],
              [-1.4142,  1.37281,  0.92582],
              [ 0.7071, -0.98058, -1.38873]])
), 'Тест не пройден. Некорректный результат scaler.transform(matrix)'

print("Выполнено")
score += 1
```

Задание №5

```python
def antiderivative(coefs: np.array, const: float) -> np.array:
    """
    Вычислить первообразную полинома.

    coefs — массив коэффициентов полинома
    const — произвольная постоянная

    Вход: [8, 12, 8, 1], 42
    Выход: [2., 4., 4., 1., 42.]
    """
    deliteli = np.arange(len(coefs), 0, -1)
    return np.append(coefs / deliteli, const)


coefs = np.array([4, 6, 0, 1])
const = 42.0
assert np.allclose(
    antiderivative(coefs, const),
    np.array([1., 2., 0., 1., 42.])
), 'Тест не пройден.'

coefs = np.array([1, 7, -12, 21, -6])
const = 42.0
assert np.allclose(
    antiderivative(coefs, const),
    np.array([ 0.2, 1.75, -4., 10.5, -6., 42.])
), 'Тест не пройден.'

print("Выполнено")
score += 1

print('Итоговый балл:', score)
```

Источники:
https://numpy.org/doc/stable/reference/generated/numpy.block.html  
https://numpy.org/doc/stable/reference/generated/numpy.diag.html  
https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html  
https://codechick.io/reference/numpy/index-fancy  
https://pythonist.ru/funkcziya-np-arange/

```python

```
