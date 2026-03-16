import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import os
# 1. Загрузка данных
dtypes = {
    'title': 'category',
    'x': 'float32', 'y': 'float32', 'B': 'float32', 'J_c': 'float32',
    'dB_dx': 'float32', 'dB_dy': 'float32', 'Ic': 'float32', 'Rn': 'float32', 'n': 'float32'
}
current_dir = os.path.dirname(os.path.abspath(__file__))
# Поднимаемся на уровень выше и заходим в папку data
file_path = os.path.join(current_dir, '..', 'data', 'result_with_vac2_median.csv')
df = pd.read_csv(file_path, dtype=dtypes)

df = df[df["J_c"] > 1e4] # Вернули фильтрацию, как в Ridge
print(f"Образцов: {df['title'].nunique()}, Точек: {len(df)}")

# 2. Упрощенный пайплайн
# для случаного леса не нужны StandardScaler и PCA
features = ['x', 'y', 'B', 'dB_dx', 'dB_dy', 'Ic', 'Rn', 'n']
X = df[features].values
y = df['J_c'].values
groups = df['title'].cat.codes.values

# 3. Кросс-валидация и визуализация
plt.figure(figsize=(10, 8))
ax = plt.gca()

# Для сохранения метрик
metrics = {'R2': [], 'MAE': [], 'RMSE': [], 'MAPE': []}

# Используем 5 фолдов, как в Ridge
gkf = GroupKFold(n_splits=5) 

for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
    print(f"Обработка фолда {fold+1}/5")
    
    # Разделение данных
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    # Обучение модели (Тюнинг гиперпараметров)
    model = RandomForestRegressor(
        n_estimators=100,      # Увеличили до 100 для стабильности
        max_depth=12,          # Увеличили глубину, чтобы лес мог ловить сложные зависимости
        min_samples_split=5,   # Уменьшили, чтобы деревья были чуть детальнее
        n_jobs=-1,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # Предсказание
    preds = model.predict(X_test)
    
    # Расчет метрик
    metrics['R2'].append(r2_score(y_test, preds))
    metrics['MAE'].append(mean_absolute_error(y_test, preds))
    metrics['RMSE'].append(np.sqrt(mean_squared_error(y_test, preds)))
    
    # Расчет MAPE (с защитой от деления на ноль)
    mape = np.mean(np.abs((y_test - preds) / (y_test + 1e-8))) * 100
    metrics['MAPE'].append(mape)
    
    # Построение точек для текущего фолда
    ax.scatter(y_test, preds, alpha=0.3, s=15, label=f'Фолд {fold+1}')
    
    # Очистка памяти
    del X_train, X_test, preds
    import gc; gc.collect()

# 4. Добавление линии идеального прогноза
lim_min = min(y.min(), df['J_c'].min())
lim_max = max(y.max(), df['J_c'].max())
ax.plot([lim_min, lim_max], [lim_min, lim_max], 'r--', linewidth=2, label='Идеальный прогноз')

# 5. Добавление метрик на график
avg_r2 = np.mean(metrics['R2'])
avg_mae = np.mean(metrics['MAE'])
avg_rmse = np.mean(metrics['RMSE'])
avg_mape = np.mean(metrics['MAPE'])

textstr = '\n'.join((
    f'Средний R² = {avg_r2:.3f}',
    f'Средняя MAE = {avg_mae:.2e} А/м²',
    f'Средняя RMSE = {avg_rmse:.2e} А/м²',
    f'Средний MAPE = {avg_mape:.2f}%'))
props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
ax.text(0.05, 0.95, textstr, transform=ax.transAxes,
        verticalalignment='top', bbox=props)

# 6. Настройка графика
ax.set_xlabel('Фактическая $J_c$ (А/м²)', fontsize=12)
ax.set_ylabel('Предсказанная $J_c$ (А/м²)', fontsize=12)
ax.set_title('Random Forest (GroupKFold = 5)', fontsize=14)
ax.grid(alpha=0.3)
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('rf_prediction_validation.png', dpi=150, bbox_inches='tight')
print("График сохранен как 'rf_prediction_validation.png'")
plt.show()

# Вывод метрик
print("\nМетрики по фолдам:")
for i in range(len(metrics['R2'])):
    print(f"Фолд {i+1}: R²={metrics['R2'][i]:.3f}, MAE={metrics['MAE'][i]:.2e}, RMSE={metrics['RMSE'][i]:.2e}, MAPE={metrics['MAPE'][i]:.2f}%")

print("\nСредние метрики по кросс-валидации:")
print(f"R²:   {avg_r2:.4f}")
print(f"MAE:  {avg_mae:.2e} А/м²")
print(f"RMSE: {avg_rmse:.2e} А/м²")
print(f"MAPE: {avg_mape:.2f}%")

# Вывод важности признаков (почему Лес лучше Регрессии)
importances = model.feature_importances_
feature_importance_df = pd.DataFrame({'Признак': features, 'Важность': importances})
feature_importance_df = feature_importance_df.sort_values(by='Важность', ascending=False)
print("\nВажность признаков:")
print(feature_importance_df.to_string(index=False))
