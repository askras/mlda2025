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

ЛР№5 "Метрики качества для классификации"

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
pd.set_option('display.max_columns', 500)
```

Описание данных:
* AGREEMENT_RK — уникальный идентификатор объекта в выборке
* TARGET — целевая переменная:отклик на маркетинговую кампанию (1 - отклик был зарегистрирован, 0 - отклика не было)
* AGE — возраст клиента
* SOCSTATUS_WORK_FL — социальный статус клиента относительно работы (1 - работает, 0 - не работает)
* SOCSTATUS_PENS_FL — социальный статус клиента относительно пенсии (1 - пенсионер, 0 - не пенсионер)
* GENDER — пол клиента
* CHILD_TOTAL — количество детей клиента
* DEPENDANTS — количество иждивенцев клиента
* EDUCATION — образование
* MARITAL_STATUS — семейное положение
* GEN_INDUSTRY — отрасль работы клиента
* GEN_TITLE — должность
* ORG_TP_STATE — форма собственности компании
* ORG_TP_FCAPITAL — отношение к иностранному капиталу
* JOB_DIR — направление деятельности в нутри компании
* FAMILY_INCOME — семейный доход (несколько категорий)
* PERSONAL_INCOME — личный доход клиента (в рублях)
* REG_ADDRESS_PROVINCE — область регистрации клиента
* FACT_ADDRESS_PROVINCE — область фактического пребывания клиента
* POSTAL_ADDRESS_PROVINCE — почтовый адрес область
* TP_PROVINCE — область торговой точки, где клиент брал последний кредит
* REGION_NM — регион РФ
* REG_FACT_FL — адрес регистрации и адрес фактического пребывания клиента совпадают(1 - совпадает, 0 - не совпадает)
* FACT_POST_FL — адрес фактического пребывания клиента и его почтовый адрес совпадают(1 - совпадает, 0 - не совпадает)
* REG_POST_FL — адрес регистрации клиента и его почтовый адрес совпадают(1 - совпадает, 0 - не совпадает)
* REG_FACT_POST_FL — почтовый, фактический и адрес регистрации совпадают (1 - совпадают, 0 - не совпадают)
* REG_FACT_POST_TP_FL — область регистрации, фактического пребывания, почтового адреса и область расположения торговой точки, где клиент брал кредит совпадают (1 - совпадают, 0 - не совпадают)
* FL_PRESENCE_FL — наличие в собственности квартиры (1 - есть, 0 - нет)
* OWN_AUTO — кол-во автомобилей в собственности
* AUTO_RUS_FL — наличие в собственности автомобиля российского производства ( 1 - есть, 0 - нет)
* HS_PRESENCE_FL — наличие в собственности загородного дома (1 - есть, 0 - нет)
* COT_PRESENCE_FL — наличие в собственности котеджа (1 - есть, 0 - нет)
* GAR_PRESENCE_FL — наличие в собственности гаража (1 - есть, 0 - нет)
* LAND_PRESENCE_FL — наличие в собственности земельного участка (1 - есть, 0 - нет)
* CREDIT — сумма последнего кредита клиента (в рублях)
* TERM — срок кредита
* FST_PAYMENT — первоначальный взнос (в рублях)
* DL_DOCUMENT_FL — в анкете клиент указал водительское удостоверение (1 - указал, 0 - не указал)
* GPF_DOCUMENT_FL — в анкете клиен указал ГПФ (1 - указал, 0 - не указал)
* FACT_LIVING_TERM — количество месяцев проживания по месту фактического пребывания
* WORK_TIME — время работы на текущем месте (в месяцах)
* FACT_PHONE_FL — наличие в заявке телефона по фактическому месту пребывания
* REG_PHONE_FL — наличие в заявке телефона по месту регистрации
* GEN_PHONE_FL — наличие в заявке рабочего телефона
* LOAN_NUM_TOTAL — количество ссуд клиента
* LOAN_NUM_CLOSED — количество погашенных ссуд клиента
* LOAN_NUM_PAYM — количество платежей, которые сделал клиент
* LOAN_DLQ_NUM — количество просрочек, допущенных клиентом
* LOAN_MAX_DLQ — номер максимальной просрочки, допущенной клиентом
* LOAN_AVG_DLQ_AMT — средняя сумма просрочки (в рублях)
* LOAN_MAX_DLQ_AMT — максимальная сумма просрочки (в рублях)
* PREVIOUS_CARD_NUM_UTILIZED — количество уже утилизированных карт ( если пусто - 0)

```python
data = pd.read_csv('./data/data_set.csv', delimiter=';')
```

```python
data.head()
```

```python
data.head()
```

Предобработка #1

```python
def preproc(df_input):
    drop_cols = ['EDUCATION', 'FACT_ADDRESS_PROVINCE', 'FAMILY_INCOME', 'GEN_INDUSTRY', 
                 'GEN_TITLE', 'JOB_DIR', 'MARITAL_STATUS', 'ORG_TP_FCAPITAL', 'REGION_NM', 
                 'REG_ADDRESS_PROVINCE', 'ORG_TP_STATE', 'POSTAL_ADDRESS_PROVINCE', 'TP_PROVINCE', 
                 'AGREEMENT_RK']

    # Make a copy of data
    df_temp = df_input.copy()

    # Drop the hard columns
    df_temp = df_temp.drop(drop_cols, axis=1)

    digit_cols = ['LOAN_AVG_DLQ_AMT', 'LOAN_MAX_DLQ_AMT', 'CREDIT', 'FST_PAYMENT', 'PERSONAL_INCOME']
    df_temp[digit_cols] = df_temp[digit_cols].replace(regex={',': '.'}).astype('float64')

    return df_temp
```

```python
data_preproc = preproc(data)
data_preproc.info()
```

Train / Test Split

```python
label_col = data_preproc.columns == 'TARGET'

# Take all columns that are not TARGET
X = data_preproc.loc[:, ~label_col].values

# Take TARGET column
y = data_preproc.loc[:, label_col].values.flatten()
```

```python
X[:2]
```

```python
y[:10]
```

```python
from sklearn.model_selection import train_test_split

# Split data into train and test samples
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
```

Предобработка #2

```python
# Import imputer
from sklearn.impute import SimpleImputer

# Create object of the class and set up its parameters
imp = SimpleImputer(strategy='mean') # 

# Calculate mean values for each feature
imp.fit(X_train)

# Replace missing values in train and test samples
X_train = imp.transform(X_train)
X_test = imp.transform(X_test)
```

```python
# Import StandardScaler
from sklearn.preprocessing import StandardScaler

# Create object of the class and set up its parameters
ss = StandardScaler() # Здесь должен быть ваш код

# Estimate mean and sigma values
ss.fit(X_train)

# Scale train and test samples
X_train = ss.transform(X_train) # 
X_test = ss.transform(X_test) # 
```

Обучение классификаторов

```python
# Import kNN classifier
from sklearn.neighbors import KNeighborsClassifier

# Create object of the classifier's class
knn = KNeighborsClassifier(n_neighbors=5)

# Fit the classifier
knn.fit(X_train, y_train)
```

```python
# Import Decision Tree classifier
from sklearn.tree import DecisionTreeClassifier

# Create object of the classifier's class
dt = DecisionTreeClassifier(criterion='gini', splitter='best', max_depth=None, 
                            min_samples_split=2, min_samples_leaf=10, class_weight=None)

# Fit the classifier
dt.fit(X_train, y_train)
```

```python
# Import Logistic Regression classifier
from sklearn.linear_model import LogisticRegression

# Create object of the classifier's class
logreg = LogisticRegression(penalty='l2', C=1.0, max_iter=1000, class_weight=None)

# Fit the classifier
logreg.fit(X_train, y_train)
```

Прогнозы

```python
# kNN
y_test_knn = knn.predict(X_test)

# Decision Tree
y_test_dt = dt.predict(X_test)

# Logistic Regression
y_test_logreg = logreg.predict(X_test)
```

```python
print("Truth  : ", y_test[:10])
print("kNN    : ", y_test_knn[:10])
print("DT     : ", y_test_dt[:10])
print("LogReg : ", y_test_logreg[:10])
```

прогноз вероятности положительного ответа клиентов

```python
# kNN
y_test_proba_knn = knn.predict_proba(X_test)[:, 1] # 

# Decision Tree
y_test_proba_dt = dt.predict_proba(X_test)[:, 1] #

# Logistic Regression
y_test_proba_logreg = logreg.predict_proba(X_test)[:, 1] # 
```

```python
print("Truth  : ", y_test[:10])
print("kNN    : ", y_test_proba_knn[:10])
print("DT     : ", y_test_proba_dt[:10])
print("LogReg : ", y_test_proba_logreg[:10])
```

Метрики качества для прогнозов меток

```python
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def quality_metrics_report(y_true, y_pred):
    
    tp = np.sum( (y_true == 1) * (y_pred == 1) )
    fp = np.sum( (y_true == 0) * (y_pred == 1) )
    fn = np.sum( (y_true == 1) * (y_pred == 0) )
    tn = np.sum( (y_true == 0) * (y_pred == 0) )
    
    accuracy = accuracy_score(y_true, y_pred)
    error_rate = 1 - accuracy
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    return [tp, fp, fn, tn, accuracy, error_rate, precision, recall, f1]
```

```python
metrics_report = pd.DataFrame(columns=['TP', 'FP', 'FN', 'TN', 'Accuracy', 'Error rate', 'Precision', 'Recall', 'F1'])

metrics_report.loc['kNN', :] = quality_metrics_report(y_test, y_test_knn)
metrics_report.loc['DT', :] = quality_metrics_report(y_test, y_test_dt)
metrics_report.loc['LogReg', :] = quality_metrics_report(y_test, y_test_logreg)

metrics_report
```

Метрики качества на основе вероятностей

```python
from sklearn.metrics import roc_curve, auc

fpr_knn, tpr_knn, _ = roc_curve(y_test, y_test_proba_knn)
auc_knn = auc(fpr_knn, tpr_knn)

fpr_dt, tpr_dt, _ = roc_curve(y_test, y_test_proba_dt)
auc_dt = auc(fpr_dt, tpr_dt)

fpr_logreg, tpr_logreg, _ = roc_curve(y_test, y_test_proba_logreg) # 
auc_logreg = auc(fpr_logreg, tpr_logreg) #
```

```python
plt.figure(figsize=(9, 6))
plt.plot(fpr_knn, tpr_knn, linewidth=3, label='kNN')
plt.plot(fpr_dt, tpr_dt, linewidth=5, label='DT')
plt.plot(fpr_logreg, tpr_logreg, linewidth=3, label='LogReg')

plt.xlabel('FPR', size=18)
plt.ylabel('TPR', size=18)

plt.legend(loc='best', fontsize=14)
plt.grid()
plt.show()

print('kNN ROC AUC    :', auc_knn)
print('DT ROC AUC     :', auc_dt)
print('LogReg ROC AUC :', auc_logreg)
```

Precision-Recall curve

```python
from sklearn.metrics import precision_recall_curve, average_precision_score

precision_knn, recall_knn, _ = precision_recall_curve(y_test, y_test_proba_knn)
ap_knn = average_precision_score(y_test, y_test_proba_knn)

precision_dt, recall_dt, _ = precision_recall_curve(y_test, y_test_proba_dt)
ap_dt = average_precision_score(y_test, y_test_proba_dt)

precision_logreg, recall_logreg, _ = precision_recall_curve(y_test, y_test_proba_logreg)
ap_logreg = average_precision_score(y_test, y_test_proba_logreg)
```

```python
plt.figure(figsize=(9, 6))
plt.plot(recall_knn, precision_knn, linewidth=3, label='kNN')
plt.plot(recall_dt, precision_dt, linewidth=3, label='DT')
plt.plot(recall_logreg, precision_logreg, linewidth=3, label='LogReg')

plt.xlabel('Recall', size=18)
plt.ylabel('Precision', size=18)

plt.legend(loc='best', fontsize=14)
plt.grid()
plt.show()

print('kNN AP    :', ap_knn)
print('DT AP     :', ap_dt)
print('LogReg AP :', ap_logreg)
```

Вопросы:


1. Какой классификатор лучше?
   
__Ответ:__ Проведя анализ таблицы метрик и изучив графики ROC- и PR-кривых, можно сделать вывод, что
лучшим классификатором по совокупности метрик является Дерево решений, так как оно показало лучший
баланс между Precision и Recall: F1-score = 0.111 <br/>
Хотя Логистическая регрессия имеет самую высокую Accuracy и лучший потенциал ранжирования, при стандартном пороге 0.5 она предсказывает почти все как 0 и находит лишь 1 реальный отклик, из-за чего ее Recall и F1 практически равны нулю. Дерево решений показало 45 реальных откликов, пусть и допустило большое кол-во ошибок.


2. Как можно улучшить качество моделей?

__Ответ:__ Для улучшения качества моделей можно попробовать:
* Подход изменения порога принятия решения: По умолчанию классификаторы выдают класс 1, только если вероятность > 0.5, т.к. при анализе заметно, что модель LogReg хорошо ранжирует клиентов, если верить высокому AP, но при пороге 0.5 осторожничает в своих предсказаниях, снижение порога позволит находить больше клиентов, склонных к отклику;
* Использовать параметр: При обучении моделей можно указать параметр `class_weight='balanced'` - это заставит алгоритм автоматически присваивать ошибкам на редком классе т.е. откликнувшихся клиентах, больший вес => поможет модели обращать на них больше внимания;
* Создание новых признаков: создание новых информативных признаков,таких как отношение суммы кредита к личному доходу клиента,например - даст модели больше контекста для оценки его платежеспособности и склонности к отклику,что может повлиять на улучшение качества модели.

```python

```
