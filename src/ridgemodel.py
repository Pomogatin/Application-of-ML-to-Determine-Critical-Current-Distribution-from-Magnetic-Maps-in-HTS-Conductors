'''
В отличие от классической линейной модели, ридж-регрессиия
позволяет бороться с переобучением в полиномиальных моделях высокой
степени, штрафуя за слишком большие значения коэффициентов, что важно
при работе с полиномиальными (мультиколлинеарными) признаками.
Перед обучением была реализована следующая схема, которая
совпадает с той, что описана для классической регрессии. Однако на этот раз
гиперпараметры были выбраны автоматически с использованием
GridSearchCV — метода подбора оптимальных гиперпараметров модели в
машинном обучении, основанный на исчерпывающем переборе всех
возможных комбинаций параметров и использовании кросс-валидации для
оценки качества модели.
'''
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import os

# === 1. Загрузка и фильтрация ===

current_dir = os.path.dirname(os.path.abspath(__file__))
# Поднимаемся на уровень выше и заходим в папку data
file_path = os.path.join(current_dir, '..', 'data', 'result_with_vac2_median.csv')
df = pd.read_csv(file_path)
df = df[df["J_c"] > 1e4]

# === 2. Выделяем тестовую и валидационную выборки по title ===
# только реальные экспериментальные данные для валидации и теста
# Доступные реальные: ['10', '11', '128-1.2', '128-2.1', '128-2.2', '128-3.1', '128-3.2', '129-4.2', '13', '14', '2', '3', '5', '8']
test_titles = ['128-1.2', '10', '3']
valid_titles = ['129-4.2', '14']

test = df[df['title'].isin(test_titles)]
valid = df[df['title'].isin(valid_titles)]
train = df[~df['title'].isin(test_titles + valid_titles)]

# Защита от пустых массивов
assert len(train) > 0, "Обучающая выборка пуста!"
assert len(valid) > 0, "Валидационная выборка пуста!"
assert len(test) > 0, "Тестовая выборка пуста!"

features = ["x", "y", "B", "dB_dx", "dB_dy", "Ic", "Rn", "n"]

X_train = train[features].values
y_train = train["J_c"].values
groups = train["title"].values # Важно для GroupKFold!

X_valid = valid[features].values
y_valid = valid["J_c"].values

X_test = test[features].values
y_test = test["J_c"].values

# === 3. Предобработка ===
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_valid_scaled = scaler.transform(X_valid)
X_test_scaled = scaler.transform(X_test)

# ГИПЕРПАРАМЕТР 1: Степень полинома
polydegree = 2
poly = PolynomialFeatures(degree=polydegree, include_bias=False)
X_train_poly = poly.fit_transform(X_train_scaled)
X_valid_poly = poly.transform(X_valid_scaled)
X_test_poly = poly.transform(X_test_scaled)

# ГИПЕРПАРАМЕТР 2: Сколько дисперсии оставляем (0.99 = 99%)
pca = PCA(n_components=0.99)
X_train_final = pca.fit_transform(X_train_poly)
X_valid_final = pca.transform(X_valid_poly)
X_test_final = pca.transform(X_test_poly)

print(f"Признаков ДО полинома: {X_train_scaled.shape[1]}")
print(f"Признаков ПОСЛЕ полинома {polydegree} степени: {X_train_poly.shape[1]}")
print(f"Признаков ПОСЛЕ PCA: {X_train_final.shape[1]}\n")

# === 4. Модель Ridge + GridSearchCV (по GroupKFold) ===
# ГИПЕРПАРАМЕТР 3: Сетка поиска альфа (штрафа)
# Было: alphas = np.logspace(-3, 4, 20)
alphas = np.logspace(0, 7, 20)  # Сетка от 1 до 10 000 000
ridge = Ridge()
param_grid = {"alpha": alphas}

# ГИПЕРПАРАМЕТР 4: Количество фолдов в кросс-валидации
cv = GroupKFold(n_splits=5) 

grid = GridSearchCV(ridge, param_grid, cv=cv, scoring="neg_mean_squared_error", n_jobs=-1)
grid.fit(X_train_final, y_train, groups=groups) # Передаем groups сюда!

best_ridge = grid.best_estimator_
print(f"Лучшее найденное alpha: {grid.best_params_['alpha']:.4f}\n")

# === 5. Предсказания ===
y_train_pred = best_ridge.predict(X_train_final)
y_valid_pred = best_ridge.predict(X_valid_final)
y_test_pred = best_ridge.predict(X_test_final)

# === 6. Метрики ===
def print_metrics(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100 # +1e-8 защищает от деления на 0
    print(f"{name} R²: {r2:.4f}")
    print(f"{name} MAE: {mae:.2e}")
    print(f"{name} RMSE: {rmse:.2e}")
    print(f"{name} MAPE: {mape:.2f}%\n")

print_metrics("Train", y_train, y_train_pred)
print_metrics("Validation", y_valid, y_valid_pred)
print_metrics("Test", y_test, y_test_pred)

# === 7. Визуализация ===
plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_test_pred, label="Тест", alpha=0.6, color='blue')
plt.scatter(y_valid, y_valid_pred, label="Валидация", alpha=0.6, color='green')

min_val = min(y_test.min(), y_valid.min())
max_val = max(y_test.max(), y_valid.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', label="Идеал")

plt.xlabel("Истинное J_c")
plt.ylabel("Предсказанное J_c")
plt.title(f"Ridge (Полином. {polydegree} ст.) + GridSearchCV")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
