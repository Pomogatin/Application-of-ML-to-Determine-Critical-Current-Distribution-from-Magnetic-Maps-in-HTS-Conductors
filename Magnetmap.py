'''
После анализа экспериментальных данных было принято решение в
качестве одной из метрик датафрейма включить распределение плотности
тока Jc. Основываясь на данных карт магнитного поля было решено
использовать значения поля B в каждой точке XY, а также вычислить значения
распределения плотности тока Jc для каждой точки поля.
Для этого осуществлялась обработка данных карт магнитного захвата.
Была написана программа на языке Python 3, которая вычисляла
значения распределения плотности тока Jc для каждой точки поля на основе данных карт магнитного поля.
Программа выполняла следующие действия:
1. Чтение данных из CSV файла, содержащего значения магнитного поля B в каждой точке XY.
2. Создание pivot таблицы для удобства обработки данных.
3. Вычисление градиента магнитного поля B в каждой точке XY.
4. Вычисление приближенного критического тока Jc на основе градиента магнитного поля.
5. Создание DataFrame для хранения координат XY и соответствующих значений Jc.
6. Построение 3D графика распределения критического тока Jc в зависимости от координат XY.
'''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# Чтение данных из CSV файла и создание pivot таблицы
df = pd.read_csv("../data/parsed_data/maps/2025-03-10_13-08-06 2.csv")
pivot = df.pivot(index='y', columns='x', values='B')
# Вычисление градиента и приближенного критического тока
x_vals = pivot.columns.values
y_vals = pivot.index.values
B_grid = pivot.values
# Вычисляем градиент и приближенный критический ток
dx = np.mean(np.diff(x_vals)) * 1e-3
dy = np.mean(np.diff(y_vals)) * 1e-3
# Вычисляем градиент магнитного поля
dB_dx, dB_dy = np.gradient(B_grid, dx, dy)
J_c_approx = np.sqrt(dB_dx**2 + dB_dy**2)

mu_0 = 4 * np.pi * 1e-7
J_c_real = J_c_approx / mu_0

# Создаем DataFrame для удобства построения графика
X_grid, Y_grid = np.meshgrid(x_vals, y_vals)
J_c_real_df = pd.DataFrame({
    'x': X_grid.ravel(),
    'y': Y_grid.ravel(),
    'J_c': J_c_real.ravel()
}).dropna()
# Строим 3D график распределения критического тока
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_trisurf(J_c_real_df['x'], J_c_real_df['y'], J_c_real_df['J_c'],
                       cmap='viridis', edgecolor='none')
cbar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
cbar.set_label('J_c (A/m²)', fontsize=12)
ax.set_xlabel("x (mm)")
ax.set_ylabel("y (mm)")
ax.set_zlabel("J_c (A/m²)")
plt.show()
