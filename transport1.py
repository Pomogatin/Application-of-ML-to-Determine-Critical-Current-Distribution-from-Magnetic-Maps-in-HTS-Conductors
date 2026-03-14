'''
Необходимо было определить критический ток по полученным
ВАХ, а также определить метрики, которые могли бы быть использованы для
обучения моделей МО. В качестве первой такой метрики изначально было
предложено использовать значения напряжения в диапазоне от 0.1мкВ до
1мкВ и угол наклона аппроксимирующей кривой для значений в этом
диапазоне на логарифмической плоскости. Для этого была написана
программа на языке Python 3. Она выполняет следующие действия:
1. Читает данные из текстового файла, содержащего ВАХ.
2. Пропускает строки, которые не содержат числовые данные (например, комментарии или заголовки).
3. Разделяет строки на колонки и извлекает значения тока и напряжения.
4. Пропускает отрицательные значения напряжения, так как они не имеют физического смысла в данном контексте.
5. Сохраняет все значения тока и напряжения в отдельные списки.
6. Выделяет точки, у которых напряжение находится в диапазоне от 0.1мкВ до 1мкВ, и сохраняет их в отдельные списки.
7. Строит два графика: первый - с всеми точками и выделенным диапазоном, второй - только с выделенными точками в логарифмической шкале.
8. Выполняет линейную аппроксимацию для выделенных точек в логарифмических координатах и вычисляет угол наклона аппроксимирующей прямой относительно оси X.
9. Выводит угол наклона на экран и отображает оба графика.
'''
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
# Списки для хранения данных
all_current_A = [] # Все значения тока
all_voltage_U = [] # Все значения напряжения
highlight_current_A = [] # Ток для выделенных точек
highlight_voltage_U = [] # Напряжение для выделенных точек
negative_U = [] #отрицательные значения напряжения в файле
# Диапазон для выделения (от 0.1e-6 до 1e-6)
highlight_min = 0.2e-5
highlight_max = 1e-5
# Чтение данных из файла
with open('VAC_43 (003) 1000.txt', 'r') as file:
    for line in file:
        line = line.strip()
        # Пропускаем пустые строки и строки с некорректными данными
        if not line or line.startswith('#') or len(line.split()) < 2:
            continue
        # Разделяем строку на колонки
        columns = line.split()
        try:
            current = float(columns[0]) # Ток
            voltage = float(columns[1]) # Напряжение
            # Пропускаем отрицательные значения напряжения
            if voltage < 0:
                #print(f"Пропускаем точку с отрицательным напряжением: {voltage}")
                negative_U.append(voltage)
                continue
            all_current_A.append(current)
            all_voltage_U.append(voltage)
            # Проверяем, попадает ли напряжение в расширенный диапазон
            if (highlight_min) <= voltage <= (highlight_max):
                highlight_current_A.append(current)
                highlight_voltage_U.append(voltage)
        except ValueError:
            print(f"Пропускаем некорректную строку: {line}")
# Сохраняем выделенные точки в отдельный массив
highlight_data = np.column_stack((highlight_current_A,highlight_voltage_U))
#print("Точки с отрицательным напряжением:")
#print(np.column_stack(negative_U))
# Выводим выделенные точки (для проверки)
#print("Выделенные точки (ток, напряжение):")
#print(highlight_data)
# Первый график (все точки и выделенный диапазон)
plt.figure(figsize=(10, 6)) # Размер графика
# Все точки (рисуем поверх заливки)
plt.scatter(
    all_current_A, all_voltage_U,
    s=10, color='blue',
    label='Все точки'
)
# Выделенные точки (рисуем поверх всего)
plt.scatter(
    highlight_current_A, highlight_voltage_U,
    s=30, color='red',
    label=f'Точки в диапазоне [{(highlight_min):.1e},{(highlight_max):.1e}]'
)
# Границы диапазона (оставлены как были)
plt.axhline(y=highlight_min, color='green', linestyle='--', label=f'Нижняя граница ({highlight_min:.1e})')
plt.axhline(y=highlight_max, color='purple', linestyle='--', label=f'Верхняя граница ({highlight_max:.1e})')
# Настройки первого графика
plt.xlabel('Сила тока, A') # Подпись оси X
plt.ylabel('Напряжение, U (Вольты)') # Подпись оси Y
plt.title('Зависимость напряжения U от силы тока A') # Заголовок
plt.legend() # Легенда
plt.grid() # Сетка
# Второй график (только выделенные точки в логарифмической шкале)
plt.figure(figsize=(10, 6)) # Размер графика
# Логарифмическая шкала по оси Y
plt.yscale('log')
# Только выделенные точки
plt.scatter(
highlight_current_A, highlight_voltage_U,
s=30, color='red',
label=f'Точки в диапазоне [{(highlight_min):.1e}, {(highlight_max):.1e}]'
)
# Границы диапазона (оставлены как были)
plt.axhline(y=highlight_min, color='green', linestyle='--', label=f'Нижняя граница ({highlight_min:.1e})')
plt.axhline(y=highlight_max, color='purple', linestyle='--', label=f'Верхняя граница ({highlight_max:.1e})')
# Линейная аппроксимация в логарифмических координатах
x_log = np.log10(highlight_current_A)
y_log = np.log10(highlight_voltage_U)
# Линейная аппроксимация
coefficients = np.polyfit(x_log, y_log, 1) # Линейная модель
slope = coefficients[0] # Наклон прямой (тангенс угла наклона)
intercept = coefficients[1] # Свободный член
# Угол наклона прямой в градусах
angle = np.degrees(np.arctan(slope))
# Построение прямой на логарифмическом графике
x_fit_log = np.linspace(min(x_log), max(x_log), 100)
y_fit_log = coefficients[0] * x_fit_log + coefficients[1]
# Обратное преобразование для отображения на логарифмическом графике
x_fit = 10**x_fit_log
y_fit = 10**y_fit_log
# Построение прямой
plt.plot(x_fit, y_fit, color='orange',
label=f'Аппроксимирующая прямая: угол наклона = {angle:.2f}°')
# Вывод угла наклона
print(f"Угол наклона прямой относительно оси X: {angle:.2f}°")
# Настройки второго графика
plt.xlabel('Сила тока, A (логарифмическая шкала)') # Подпись оси X
plt.ylabel('Напряжение, U (логарифмическая шкала)') # Подпись оси Y
plt.title('Точки в диапазоне с аппроксимирующей прямой (логарифмическая шкала)') # Заголовок
plt.legend() # Легенда
plt.grid(which='both', linestyle='--', linewidth=0.5) # Сетка для логарифмической шкалы
# Показать оба графика
plt.show()