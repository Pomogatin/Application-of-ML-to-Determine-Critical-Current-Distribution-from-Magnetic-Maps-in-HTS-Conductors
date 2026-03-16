'''
Некоторые данные ВАХ сохранились только в изображениях графиков,
для восстановления по изображениям данных ВАХ была написана программа
распознавания пикселей на графике на языке Python 3.
'''
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import MeanShift, estimate_bandwidth
# Загрузка изображения
image = cv2.imread("VAC_43 (003).png")
if image is None:
    print("Ошибка: Не удалось загрузить изображение!")
    exit()
# Конвертация в HSV
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
height, width = image.shape[:2]
# Подготовка данных для кластеризации
pixels = hsv.reshape((-1, 3))
# Параметры кластеризации
sample_size = 1000 # Размер подвыборки
quantile = 0.1 # Параметр для оценки bandwidth
# Случайная подвыборка пикселей
np.random.seed(42)
sample_indices = np.random.choice(pixels.shape[0], sample_size, replace=False)
sample = pixels[sample_indices]
# Оценка bandwidth
bandwidth = estimate_bandwidth(sample, quantile=quantile, n_samples=500)
if bandwidth <= 0:
    bandwidth = 0.1
# Кластеризация MeanShift
ms = MeanShift(bandwidth=bandwidth, bin_seeding=True)
ms.fit(sample)
# Получение меток всех пикселей
labels = ms.predict(pixels)
label_image = labels.reshape((height, width))
# Определение фонового кластера
unique_labels, counts = np.unique(labels, return_counts=True)
if len(unique_labels) == 0:
    print("Ошибка: Не удалось определить кластеры.")
    exit()
background_label = unique_labels[np.argmax(counts)]
# Создание масок для каждого кластера, кроме фонового
masks = []
for label in unique_labels:
    if label == background_label:
        continue
    mask = (label_image == label).astype(np.uint8) * 255
    masks.append(mask)
if not masks:
    print("Ошибка: Линии не обнаружены.")
    exit()
# Морфологические операции
kernel = np.ones((5, 5), np.uint8)
processed_masks = []
for mask in masks:
    processed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, kernel)
    processed_masks.append(processed)
# Функция извлечения точек
def extract_points(contours):
    points = []
    for cnt in contours:
        cnt = cnt.squeeze()
        if cnt.ndim == 1:
            cnt = cnt.reshape(1, -1)
        points.extend(cnt)
    return np.array(points)
# Калибровка осей
x_min_px, x_max_px = 0, 2204 # Примерные значения
y_min_px, y_max_px = 0, 1775
x_min_real, x_max_real = 0, 180
y_min_real, y_max_real = 0, 20e-6
def calibrate(points):
    if points.ndim != 2 or len(points) == 0:
        return np.array([])
    x = np.interp(points[:, 0], [x_min_px, x_max_px], [x_min_real, x_max_real])
    y = np.interp(points[:, 1], [y_min_px, y_max_px], [y_max_real, y_min_real])
    return np.column_stack((x, y))
# Обработка каждой маски
all_data = []
for i, mask in enumerate(processed_masks):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
# Фильтрация контуров по площади
    min_area = 50
    filtered_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]
    if not filtered_contours:
        continue
    points = extract_points(filtered_contours)
    if len(points) == 0:
        continue
    data = calibrate(points)
    if len(data) == 0:
        continue
    all_data.append(data)
    np.savetxt(f"line_{i+1}.txt", data, delimiter=" ", header="#Current(A) Voltage(V)", comments="")
# Визуализация
plt.figure(figsize=(12, 8))
colors = plt.cm.tab10(np.linspace(0, 1, len(all_data)))
for idx, data in enumerate(all_data):
    plt.scatter(data[:, 0], data[:, 1], s=2, color=colors[idx], label=f'Line {idx+1}')
plt.xlabel("Current (A)")
plt.ylabel("Voltage (V)")
plt.title("Recovered IV Characteristics")
plt.grid(True)
plt.legend()
plt.show()
# Вывод масок
for i, mask in enumerate(processed_masks):
    plt.figure()
    plt.imshow(mask, cmap='gray')
    plt.title(f'Маска линии {i+1}')
    plt.show()