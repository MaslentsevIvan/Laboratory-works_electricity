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

# ------------------- ДАННЫЕ -------------------
excel_path = "АЧХ.xlsx"
df = pd.read_excel(excel_path, sheet_name="Лист1", header=None)

series1_name = str(df.iloc[0, 0]) if pd.notna(df.iloc[0, 0]) else "Серия 1"   # напр., «С3»
series2_name = str(df.iloc[0, 9]) if pd.notna(df.iloc[0, 9]) else "Серия 2"   # напр., «С6»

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

n1, n2 = extract_n(series1_name), extract_n(series2_name)
cn1, cn2 = cn_latex(series1_name), cn_latex(series2_name)

# ------------------- НОРМАЛИЗАЦИЯ -------------------
def normalize(f, u):
    mask = np.isfinite(f) & np.isfinite(u)
    f, u = f[mask], u[mask]
    i0 = int(np.nanargmax(u))
    f0, U0 = float(f[i0]), float(u[i0])
    x = f / f0              # x = f/f0n
    y = u / U0              # y = U/Umax
    return x, y, f0, U0, i0

x1, y1, f01, U01, i01 = normalize(f1, u1)
x2, y2, f02, U02, i02 = normalize(f2, u2)

# --- Вертикальные ошибки: U и U_max по 5% -> ~7.07% для y ---
ERR_REL = (2 * 0.05**2) ** 0.5  # ≈ 0.070710678
yerr1 = ERR_REL * y1
yerr2 = ERR_REL * y2

# ------------------- ПОИСК ПЕРЕСЕЧЕНИЙ y=0.707 -------------------
def interp_x_at_y(x, y, y_target):
    mask = np.isfinite(x) & np.isfinite(y)
    xs, ys = x[mask], y[mask]
    order = np.argsort(xs); xs, ys = xs[order], ys[order]
    crossings = []
    for i in range(len(xs) - 1):
        y0 = ys[i] - y_target
        y1_ = ys[i + 1] - y_target
        if y0 == 0:
            crossings.append(float(xs[i]))
        if y0 * y1_ < 0:
            t = (0 - y0) / (y1_ - y0)
            crossings.append(float(xs[i] + t * (xs[i + 1] - xs[i])))
    crossings = sorted(set(crossings))
    xL = max([c for c in crossings if c <= 1], default=np.nan)
    xR = min([c for c in crossings if c >= 1], default=np.nan)
    return xL, xR

def q_and_uncertainty(x, y, yerr, y_target=0.707):
    xL, xR = interp_x_at_y(x, y, y_target)
    if not (np.isfinite(xL) and np.isfinite(xR) and xR > xL):
        return np.nan, np.nan, (xL, xR)
    Q = 1.0 / (xR - xL)
    # оценка неопределённости через y±err
    xL_min, xR_max = interp_x_at_y(x, y - yerr, y_target)
    xL_max, xR_min = interp_x_at_y(x, y + yerr, y_target)
    candidates = []
    if np.isfinite(xL_min) and np.isfinite(xR_max) and xR_max > xL_min:
        candidates.append(1.0 / (xR_max - xL_min))
    if np.isfinite(xL_max) and np.isfinite(xR_min) and xR_min > xL_max:
        candidates.append(1.0 / (xR_min - xL_max))
    dQ = max(abs(Q - c) for c in candidates) if candidates else np.nan
    return Q, dQ, (xL, xR)

Q1, dQ1, (xL1, xR1) = q_and_uncertainty(x1, y1, yerr1)
Q2, dQ2, (xL2, xR2) = q_and_uncertainty(x2, y2, yerr2)

# -------- Консольный вывод координат уровня 0.707 --------
print("=== Уровень y = 0.707 ===")
if np.isfinite(xL1) and np.isfinite(xR1):
    print(f"{series1_name}: x_L={xL1:.6f}, x_R={xR1:.6f};  f_L={f01*xL1:.6f} кГц, f_R={f01*xR1:.6f} кГц")
else:
    print(f"{series1_name}: пересечения не найдены")
if np.isfinite(xL2) and np.isfinite(xR2):
    print(f"{series2_name}: x_L={xL2:.6f}, x_R={xR2:.6f};  f_L={f02*xL2:.6f} кГц, f_R={f02*xR2:.6f} кГц")
else:
    print(f"{series2_name}: пересечения не найдены")

# ------------------- ГРАФИК -------------------
fig, ax = plt.subplots(figsize=(8, 6))

# Интерполированные линии (цвета сохранены: красная/зелёная)
def line_xy(x, y, num=600):
    order = np.argsort(x); xs, ys = x[order], y[order]
    xx = np.linspace(xs.min(), xs.max(), num)
    yy = np.interp(xx, xs, ys)
    return xx, yy

lx1, ly1 = line_xy(x1, y1)
lx2, ly2 = line_xy(x2, y2)

ax.plot(lx1, ly1, color='red',         lw=1.2, ls='-',  label='_nolegend_')
ax.plot(lx2, ly2, color='ForestGreen', lw=1.2, ls='-',  label='_nolegend_')

# Точки — синие кружки с чёрными «усиками»
ax.errorbar(x1, y1, yerr=yerr1, fmt='o', color='blue', ecolor='black', capsize=3, label='_nolegend_')
ax.errorbar(x2, y2, yerr=yerr2, fmt='o', color='blue', ecolor='black', capsize=3, label='_nolegend_')

# Линия уровня 0.707 и вертикали x_L, x_R
ax.axhline(0.707, color='gray', lw=1, ls='--')
for xx in [xL1, xR1]:
    if np.isfinite(xx): ax.vlines([xx], 0, 0.707, colors='red',         linestyles=':', lw=1)
for xx in [xL2, xR2]:
    if np.isfinite(xx): ax.vlines([xx], 0, 0.707, colors='ForestGreen', linestyles=':', lw=1)

# --- Подписи/сетка/научная нотация ---
ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
ax.set_xlabel(r"$x = f/f_{0n}$")
ax.set_ylabel(r"$y = U/U_{\max}$")
ax.set_title(r"Нормированные амплитудно-частотные характеристики")
ax.grid(True)

# --- Центрирование по x=1 ---
xmin = np.nanmin(np.concatenate([x1, x2]))
xmax = np.nanmax(np.concatenate([x1, x2]))
r = max(1 - xmin, xmax - 1.0)
pad = 0.10
ax.set_xlim(1 - r * (1 + pad), 1 + r * (1 + pad))

# По Y — небольшое поле
ymin = np.nanmin(np.concatenate([y1, y2]))
ymax = np.nanmax(np.concatenate([y1, y2]))
yr = (ymax - ymin)
ax.set_ylim(ymin - 0.1*yr, ymax + 0.1*yr)

# -------- ЛЕГЕНДА ВНУТРИ СНИЗУ --------
from matplotlib.lines import Line2D
legend_handles = [
    Line2D([0], [0], color='red', lw=2,
           label=rf"{series1_name}: {cn1}; $f_{{0{n1}}}={f01:.3f}$ кГц; $Q={Q1:.2f}\pm{(0 if np.isnan(dQ1) else dQ1):.2f}$"),
    Line2D([0], [0], color='ForestGreen', lw=2,
           label=rf"{series2_name}: {cn2}; $f_{{0{n2}}}={f02:.3f}$ кГц; $Q={Q2:.2f}\pm{(0 if np.isnan(dQ2) else dQ2):.2f}$"),
    Line2D([0], [0], marker='o', color='none', markerfacecolor='blue', markeredgecolor='blue',
           label=rf"Экспериментальные точки (погр. по OY {ERR_REL*100:.1f}%)"),
    Line2D([0], [0], color='gray', lw=1, ls='--', label=r"Уровень $y=0.707$"),
]
# внутри осей снизу, по центру
ax.legend(handles=legend_handles, loc='lower center', bbox_to_anchor=(0.4, 0.02),
          frameon=True)

# ------------------- СОХРАНЕНИЕ -------------------
out = "plot_p13.pdf"
plt.savefig(out)
try:
    os.startfile(out)  # type: ignore[attr-defined]
except Exception:
    pass