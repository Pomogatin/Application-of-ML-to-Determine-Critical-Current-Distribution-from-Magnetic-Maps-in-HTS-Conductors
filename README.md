# Применение моделей машинного обучения для определения распределения критического тока по картам захваченного магнитного потока в сверхпроводниках
*(Application of ML to Determine Critical Current Distribution from Magnetic Maps in HTS Conductors)*

🇷🇺 **[Русская версия ниже](#русский)** | 🇬🇧 **[English version below](#english)**

---

<a name="русский"></a>
## 🇷🇺 Описание проекта (RU)

Репозиторий содержит программный код, разработанный в рамках магистерской диссертации: **«Применение моделей машинного обучения для определения распределения критического тока по картам захваченного магнитного потока в сверхпроводниках»** (Московский авиационный институт, 2025).

Критический ток ($I_c$) и его плотность ($J_c$) — ключевые параметры высокотемпературных сверхпроводников (ВТСП), ограничивающие их применение в наукоемких областях (сверхпроводящие кабели, МРТ-томографы, магнитные системы). Традиционные методы измерения имеют недостатки: транспортный метод дает только усредненное значение $I_c$, скрывая локальные дефекты, а метод магнитного захвата требует решения математически неоднозначной и вычислительно сложной обратной задачи Био-Савара-Лапласа.

**Цель этого проекта** — обойти аналитические сложности инверсных задач и разработать гибридную методику определения плотности критического тока $J_c(x,y)$ на основе интеграции данных магнитного сканирования и вольтамперных характеристик (ВАХ) с использованием моделей машинного обучения.

### 🔬 Исходные данные для анализа
Алгоритмы обучались на основе двух типов физических измерений, проведенных для серии образцов ВТСП-лент:

1. **Вольтамперные характеристики (ВАХ):** Cнятые вольтамперные характеристики из которых извлекались макроскопические параметры ленты ($I_c$, $R_n$, $n$).
2. **Карты магнитного захвата:** 2D-распределение магнитной индукции $B_z$ над поверхностью сверхпроводника, используемое для расчета локальных градиентов поля ($\nabla B_x, \nabla B_y$).

<p align="center">
  <img src="images/vac_example.png" width="45%" alt="Пример вольтамперной характеристики (ВАХ)">
  &nbsp; &nbsp; &nbsp; &nbsp;
  <img src="images/magnet_map_example.png" width="45%" alt="Пример карты магнитного захвата">
</p>
<p align="center"><i>Слева: Пример ВАХ. Справа: 3D-визуализация карты захваченного магнитного потока.</i></p>

### 🛠 Стек технологий и задачи алгоритмов
- **Язык:** Python 3
- **Обработка данных (`src/1_data_parsing.py`):** Извлечение параметров $I_c$, $R_n$, $n$ из графиков ВАХ (с помощью `OpenCV` и кластеризации `scikit-learn`), расчет градиентов магнитного поля ($\nabla B_x, \nabla B_y$) по 2D-картам магнитного захвата и формирование единого обучающего датасета с помощью `pandas`.
- **Машинное обучение (`scikit-learn`):**
  - `polynomregression.py` — Базовая полиномиальная регрессия с понижением размерности (PCA).
  - `ridgemodel.py` — Ridge-регрессия с $L2$-регуляризацией и подбором гиперпараметров через `GridSearchCV` для борьбы с мультиколлинеарностью.
  - `randomforestmodel.py` — Ансамблевая модель Random Forest, показавшая наилучшую обобщающую способность при предсказании локальных провалов $J_c$ в областях микродефектов.

### 📊 Ключевые результаты и сравнение моделей

Ниже представлена сводная таблица эффективности обученных моделей машинного обучения при предсказании $J_c$ на валидационных (новых) данных:

| Модель | $R^2$ (Validation) | MAE (А/м²) | RMSE (А/м²) | MAPE (%) |
| :--- | :--- | :--- | :--- | :--- |
| **Полиномиальная регрессия** | 0.818 | $4.74 \times 10^8$ | $5.43 \times 10^8$ | 379.7 |
| **Ridge-регрессия** | 0.827 | $4.54 \times 10^8$ | $5.29 \times 10^8$ | 343.4 |
| **Random Forest** | **0.990*** | **$7.68 \times 10^7$** | **$2.14 \times 10^8$** | **46.2** |
*\* Для Random Forest указан средний $R^2$ на тестовых фолдах при кросс-валидации (GroupKFold).*

**Графики предсказаний моделей (Фактическое $J_c$ vs Предсказанное $J_c$):**

*Полиномиальная регрессия:*
<p align="center"><img src="images/poly_validation_plot.png" width="600" alt="График полиномиальной регрессии"></p>

*Ridge-регрессия:*
<p align="center"><img src="images/ridge_validation_plot.png" width="600" alt="График Ridge регрессии"></p>

*Random Forest:*
<p align="center"><img src="images/rf_prediction_validation.png" width="600" alt="График Random Forest"></p>

### 💡 Основные выводы
- Обученная модель Random Forest достигла коэффициента детерминации **$R^2 \approx 0.99$** на кросс-валидации (GroupKFold по образцам).
- Анализ важности признаков (Feature Importances) доказал, что локальные параметры магнитного поля (компонента $B$ и её градиент $\nabla B_y$) вносят **более 90% вклада** в успешный прогноз $J_c$, в то время как глобальные характеристики ($I_c, R_n$) имеют вторичное значение.
- **Важное примечание о данных:** Из-за отсутствия экспериментальных ВАХ для части образцов (неудовлетворительные данные - во время снятия характеристик образец перегорел), пропуски в макропараметрах ($I_c$, $R_n$, $n$) были заполнены медианными значениями по датасету. Как показал анализ Feature Importances, Случайный лес успешно проигнорировал эти искусственно сглаженные признаки, отдав 90% веса локальным характеристикам магнитного поля ($B$, $\nabla B_y$).
- Разработанные алгоритмы позволяют заменить вычислительно тяжелое 3D-моделирование (занимающее часы/дни) на быстрый прогноз (занимающий секунды), что критически важно для промышленного неразрушающего контроля ВТСП лент.

---

**Автор:** Хохряков Владимир Александрович  
**Научные и исследовательские базы:** 
- Московский авиационный институт (национальный исследовательский университет)
- НИЦ «Курчатовский институт»

---

<a name="english"></a>
## 🇬🇧 Project Description (EN)

This repository contains the source code developed for the Master's Thesis: **"Application of machine learning models to determine the critical current distribution from trapped magnetic flux maps in superconductors"** (Moscow Aviation Institute, 2025).

Critical current ($I_c$) and its density ($J_c$) are the most crucial parameters of High-Temperature Superconductors (HTS). Traditional measurement methods have limitations: the transport method provides only an averaged $I_c$ value (masking local microdefects), while the magnetic trapping method requires solving the mathematically ill-posed and computationally expensive inverse Biot-Savart-Laplace problem.

**The goal of this project** is to bypass the analytical complexities of inverse problems and develop a hybrid methodology for predicting the critical current density distribution $J_c(x,y)$ by integrating magnetic scanning data and current-voltage characteristics (CVC) using machine learning models.

### 🔬 Raw Data for Analysis
The algorithms were trained using two types of physical measurements collected from a series of HTS tape samples:

1. **Current-Voltage Characteristics (CVC):** Experimental graphs from which macroscopic tape parameters ($I_c$, $R_n$, $n$-value) were extracted.
2. **Trapped Magnetic Flux Maps:** 2D distribution of the magnetic induction $B_z$ above the superconductor surface, used to calculate local field gradients ($\nabla B_x, \nabla B_y$).

<p align="center">
  <img src="images/vac_example.png" width="45%" alt="CVC Example">
  &nbsp; &nbsp; &nbsp; &nbsp;
  <img src="images/magnet_map_example.png" width="45%" alt="Magnetic Map Example">
</p>
<p align="center"><i>Left: CVC Example. Right: 3D Visualization of a Trapped Magnetic Flux Map.</i></p>

### 🛠 Tech Stack & Algorithm Workflows
- **Language:** Python 3
- **Data Processing (`src/1_data_parsing.py`):** Extracting $I_c$, $R_n$, and $n$-value parameters from CVC graphs (using `OpenCV` and `scikit-learn` clustering), calculating magnetic field gradients ($\nabla B_x, \nabla B_y$) from 2D magnetic maps, and building a unified training dataset using `pandas`.
- **Machine Learning (`scikit-learn`):**
  - `polynomregression.py` — Baseline polynomial regression with dimensionality reduction (PCA).
  - `ridgemodel.py` — Ridge regression with $L2$ regularization and hyperparameter tuning via `GridSearchCV` to combat multicollinearity.
  - `randomforestmodel.py` — Random Forest ensemble model, which demonstrated the best generalization ability in predicting local $J_c$ drops in microdefect areas.

### 📊 Key Results
- The trained Random Forest model achieved a coefficient of determination **$R^2 \approx 0.99$** on cross-validation (GroupKFold grouped by sample ID).
- Feature Importance analysis proved that local magnetic field parameters ($B$ component and its gradient $\nabla B_y$) contribute **over 90%** to the successful $J_c$ prediction, whereas global macroscopic characteristics ($I_c, R_n$) are secondary.
- **Data Note:** Due to the lack of experimental CVC data for some samples (samples burned out during testing), missing macroparameters ($I_c, R_n, n$) were filled with median values. Feature Importance analysis showed that the Random Forest successfully ignored these artificially smoothed features, giving 90% weight to local magnetic field characteristics ($B, \nabla B_y$).
- The developed algorithms make it possible to replace computationally heavy 3D physical modeling (which takes hours/days) with rapid ML predictions (taking seconds), which is highly demanded for industrial non-destructive quality control of HTS tapes.

---
**Author:** Vladimir Khokhriakov  
**Research Institutions:** 
- Moscow Aviation Institute (National Research University)
- National Research Center "Kurchatov Institute"
