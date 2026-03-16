'''
Была написана программа на языке Python 3, которая извлекала данные
из текстовых файлов ВАХ и карт магнитного потока, и, на основе написанных
ранее программ, вычисляла метрики и осуществила парсинг данных в один csv файл.
'''
import os
import re
import numpy as np
import pandas as pd

mu_0 = 4 * np.pi * 1e-7

# ─── Функции для ВАХ (из transport1-3.py) ───────────────────────────────────

def extract_Ic(df_vax, criterion=1e-6):
    """Критический ток по критерию напряжения 1 мкВ"""
    df = df_vax[df_vax['U'] > 0].sort_values('I')
    if len(df) < 2:
        return np.nan
    try:
        idx = np.searchsorted(df['U'].values, criterion)
        if idx == 0 or idx >= len(df):
            return np.nan
        I1, U1 = df['I'].iloc[idx - 1], df['U'].iloc[idx - 1]
        I2, U2 = df['I'].iloc[idx],     df['U'].iloc[idx]
        return I1 + (criterion - U1) * (I2 - I1) / (U2 - U1)
    except Exception:
        return np.nan

def extract_Rn(df_vax, top_fraction=0.1):
    """Нормальное сопротивление из верхней части ВАХ"""
    df = df_vax[df_vax['U'] > 0].sort_values('I')
    if len(df) < 5:
        return np.nan
    try:
        n_top = max(5, int(len(df) * top_fraction))
        top = df.tail(n_top)
        coeffs = np.polyfit(top['I'].values, top['U'].values, 1)
        return coeffs[0]  # наклон = R_n (Ом)
    except Exception:
        return np.nan

def extract_power_law(df_vax, v_min=0.2e-5, v_max=1e-5):
    """n-значение из логарифмической аппроксимации (из transport1-3.py)"""
    df = df_vax[
        (df_vax['U'] >= v_min) & (df_vax['U'] <= v_max) &
        (df_vax['U'] > 0) & (df_vax['I'] > 0)
    ]
    if len(df) < 3:
        return np.nan
    try:
        coeffs = np.polyfit(np.log10(df['I'].values), np.log10(df['U'].values), 1)
        return coeffs[0]  # slope = n
    except Exception:
        return np.nan

# ─── Функция для карт поля (из Magnetmap-2.py) ──────────────────────────────

def calculate_jc(df_map):
    """Вычисление Jc, dB_dx, dB_dy из карты магнитного поля"""
    pivot  = df_map.pivot(index='y', columns='x', values='B')
    x_vals = pivot.columns.values
    y_vals = pivot.index.values
    B_grid = pivot.values

    dx = np.mean(np.diff(x_vals)) * 1e-3  # мм → м
    dy = np.mean(np.diff(y_vals)) * 1e-3

    dB_dx, dB_dy = np.gradient(B_grid, dx, dy)
    J_c_real = np.sqrt(dB_dx**2 + dB_dy**2) / mu_0

    X_grid, Y_grid = np.meshgrid(x_vals, y_vals)

    return pd.DataFrame({
        'x':     X_grid.ravel() * 1e-3,   # мм → м (как в result_with_vac.csv)
        'y':     Y_grid.ravel() * 1e-3,
        'B':     B_grid.ravel(),
        'J_c':   J_c_real.ravel(),
        'dB_dx': dB_dx.ravel(),
        'dB_dy': dB_dy.ravel(),
    }).dropna()

# ─── Основной парсер ─────────────────────────────────────────────────────────

def parse_data(map_dir='maps/', vax_dir='vax/', output_file='combined_data.csv'):
    """Основная функция парсинга данных"""

    # 1. Сбор данных ВАХ
    vax_data = {}
    for filename in os.listdir(vax_dir):
        if filename.endswith('.csv'):
            title_match = re.match(r'(.*)_vax\.csv', filename)
            if title_match:
                title = title_match.group(1)
                try:
                    df_vax = pd.read_csv(os.path.join(vax_dir, filename))
                    if {'I', 'U'}.issubset(df_vax.columns):
                        vax_data[title] = {
                            'Ic': extract_Ic(df_vax),
                            'Rn': extract_Rn(df_vax),
                            'n':  extract_power_law(df_vax)
                        }
                except Exception as e:
                    print(f"Ошибка обработки ВАХ {filename}: {e}")

    # 2. Обработка карт магнитного поля
    all_data = []
    for filename in os.listdir(map_dir):
        if filename.endswith('.csv'):
            title_match = re.match(r'(.*)_map\.csv', filename)
            if title_match:
                title = title_match.group(1)
                if title not in vax_data:
                    print(f"Предупреждение: для {title} нет данных ВАХ")
                try:
                    df_map = pd.read_csv(os.path.join(map_dir, filename))
                    if not {'x', 'y', 'B'}.issubset(df_map.columns):
                        print(f"Ошибка: в {filename} нет нужных колонок")
                        continue
                    df_jc = calculate_jc(df_map)
                    df_jc['title'] = title
                    df_jc['Ic'] = vax_data[title]['Ic'] if title in vax_data else np.nan
                    df_jc['Rn'] = vax_data[title]['Rn'] if title in vax_data else np.nan
                    df_jc['n']  = vax_data[title]['n']  if title in vax_data else np.nan
                    all_data.append(df_jc)
                except Exception as e:
                    print(f"Ошибка обработки карты {filename}: {e}")

    # 3. Объединение и сохранение
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        combined_df = combined_df[['title', 'x', 'y', 'B', 'J_c', 'dB_dx', 'dB_dy', 'Ic', 'Rn', 'n']]
        combined_df.to_csv(output_file, index=False)
        print(f"Данные сохранены в {output_file}")
        print(f"Обработано образцов: {len(vax_data)}")
        print(f"Всего точек данных: {len(combined_df)}")
        return combined_df
    else:
        print("Ошибка: нет данных для сохранения")
        return None

if __name__ == "__main__":
    df = parse_data(
        map_dir='path/to/map_files/',
        vax_dir='path/to/vax_files/',
        output_file='result_with_vac.csv'
    )
