import os
import re
import numpy as np
import pandas as pd
import matplotlib as mpl

# --- БЭКЕНД ДОЛЖЕН БЫТЬ ВЫБРАН ДО ИМПОРТА pyplot ---
mpl.use('pgf')
import matplotlib.pyplot as plt  # noqa: E402

# ------------------- НАСТРОЙКИ LaTeX/PGF -------------------
mpl.rcParams.update({
    "pgf.texsystem": "lualatex",
    "font.family": "serif",
    "text.usetex": True,
    "pgf.rcfonts": False,
    "pgf.preamble": "\n".join([
        r'\usepackage{fontspec}',
        r'\usepackage{amsmath}',
        r'\usepackage{polyglossia}',
        r'\setmainlanguage{russian}',
        r'\newfontfamily\russianfont{CMU Serif}',
        r'\usepackage[dvipsnames]{xcolor}',
    ])
})

# ------------------- ЗАГРУЗКА ДАННЫХ -------------------
excel_path = "АЧХ.xlsx"
df = pd.read_excel(excel_path, sheet_name="Лист1", header=None)

series1_name = str(df.iloc[0, 0]) if pd.notna(df.iloc[0, 0]) else "Серия 1"  # ожидаем «С3»
series2_name = str(df.iloc[0, 9]) if pd.notna(df.iloc[0, 9]) else "Серия 2"  # ожидаем «С6»

# РОВНО УКАЗАННЫЕ ДИАПАЗОНЫ
f1 = pd.to_numeric(df.iloc[2:40, 2], errors='coerce').to_numpy()
u1 = pd.to_numeric(df.iloc[2:40, 3], errors='coerce').to_numpy()
f2 = pd.to_numeric(df.iloc[2:39, 11], errors='coerce').to_numpy()
u2 = pd.to_numeric(df.iloc[2:39, 12], errors='coerce').to_numpy()

# Таблица C_n (нФ)
C_list_nF = {1: 22.0, 2: 33.1, 3: 47.9, 4: 57.4, 5: 66.7, 6: 82.1, 7: 99.6}

def extract_n(label: str) -> int | None:
    m = re.search(r'(\d+)', label)
    return int(m.group(1)) if m else None

def cn_latex(label: str) -> str:
    n = extract_n(label)
    if n in C_list_nF:
        return rf"$C_{{{n}}}={C_list_nF[n]:.1f}$ нФ"
    return r"$C_{n}=?$"

cn1 = cn_latex(series1_name)
cn2 = cn_latex(series2_name)

# ------------------- АППРОКСИМАЦИОННЫЕ ЛИНИИ -------------------
def interp_line(f, u, num=600):
    order = np.argsort(f)
    ff, uu = f[order], u[order]
    xg = np.linspace(ff.min(), ff.max(), num)
    yg = np.interp(xg, ff, uu)
    return xg, yg

x1, y1 = interp_line(f1, u1)
x2, y2 = interp_line(f2, u2)

# ------------------- ПОСТРОЕНИЕ -------------------
fig, ax = plt.subplots(figsize=(8, 6))

# Погрешности по OY = 5 %
yerr1 = 0.05 * np.abs(u1)
yerr2 = 0.05 * np.abs(u2)

# Аппроксимации — РАЗНЫЕ ЦВЕТА; точки — синие кружки; «усики» — чёрные
ax.plot(x1, y1, color='red',         linewidth=1.2, label='_nolegend_')
ax.plot(x2, y2, color='ForestGreen', linewidth=1.2, label='_nolegend_')
ax.errorbar(f1, u1, yerr=yerr1, fmt='o', color='blue', ecolor='black', capsize=3, label='_nolegend_')
ax.errorbar(f2, u2, yerr=yerr2, fmt='o', color='blue', ecolor='black', capsize=3, label='_nolegend_')

# Научная нотация
ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

# Подписи и заголовок
ax.set_xlabel(r"$f$, кГц")
ax.set_ylabel(r"$U(f)$, В")
ax.set_title(r"Амплитудно-частотные характеристики $U(f)$")
ax.grid(True)

# --- Пики (координаты) и номера n для f_n ---
i1 = int(np.nanargmax(u1)); U1, F1 = float(u1[i1]), float(f1[i1]); n1 = extract_n(series1_name)
i2 = int(np.nanargmax(u2)); U2, F2 = float(u2[i2]), float(f2[i2]); n2 = extract_n(series2_name)

# -------- ЕДИНАЯ ВЕРХНЯЯ ЛЕГЕНДА: цвет, C_n и координаты пика с f_n --------
from matplotlib.lines import Line2D
legend_handles = [
    Line2D([0], [0], color='red', lw=2,
           label=rf"{series1_name}: аппроксимация, {cn1}; пик: $U_{{\max}}={U1:.3f}$ В; $f_{{0_{n1}}}={F1:.3f}$ кГц"),
    Line2D([0], [0], color='ForestGreen', lw=2,
           label=rf"{series2_name}: аппроксимация, {cn2}; пик: $U_{{\max}}={U2:.3f}$ В; $f_{{0_{n2}}}={F2:.3f}$ кГц"),
    Line2D([0], [0], marker='o', color='none', markerfacecolor='blue', markeredgecolor='blue',
           label="Экспериментальные точки (погрешность по OY 5%)"),
]
ax.legend(handles=legend_handles, loc='upper left')

# ------------------- СОХРАНЕНИЕ -------------------
out = "plot_p12.pdf"
plt.savefig(out)
try:
    os.startfile(out)  # type: ignore[attr-defined]
except Exception:
    pass
