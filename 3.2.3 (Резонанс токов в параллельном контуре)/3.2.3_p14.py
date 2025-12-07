# 3.2.3_p14_oneplot.py — Нормированные ФЧХ: две серии на ОДНОМ графике
# стиль: PGF (LuaLaTeX), CMU Serif, русские подписи, точки/усики/легенда как в требованиях

import os, re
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

# =================== ДАННЫЕ ===================
df = pd.read_excel("ФЧХ.xlsx", sheet_name="Лист1", header=None)

# C3: строки 2..54, f кГц (col=2), фаза рад (col=6)
rows_c3 = slice(2, 55)
f3   = pd.to_numeric(df.iloc[rows_c3, 2], errors='coerce').to_numpy()
phi3 = pd.to_numeric(df.iloc[rows_c3, 6], errors='coerce').to_numpy()
name3 = str(df.iloc[0, 0]) if pd.notna(df.iloc[0, 0]) else "C3"

# C6: строки 2..26, f кГц (col=15), фаза рад (col=19)
rows_c6 = slice(2, 27)
f6   = pd.to_numeric(df.iloc[rows_c6, 15], errors='coerce').to_numpy()
phi6 = pd.to_numeric(df.iloc[rows_c6, 19], errors='coerce').to_numpy()
name6 = str(df.iloc[0, 13]) if pd.notna(df.iloc[0, 13]) else "C6"

# Справочные C_n для легенды (нФ)
C_n = {1: 22.0, 2: 33.1, 3: 47.9, 4: 57.4, 5: 66.7, 6: 82.1, 7: 99.6}
def C_text(lbl: str) -> str:
    m = re.search(r'(\d+)', str(lbl))
    if not m:
        return r"$C_n=?$"
    n = int(m.group(1))
    val = C_n.get(n, '?')
    return rf"$C_{{{n}}}={val}$ нФ"

# ------------------- НОРМАЛИЗАЦИЯ -------------------
def normalize_phase(f_khz: np.ndarray, phi_rad: np.ndarray):
    """x=f/f0n (f0n по нулю фазы), y=phi/pi."""
    mask = np.isfinite(f_khz) & np.isfinite(phi_rad)
    f = f_khz[mask]
    phi = phi_rad[mask]
    sgn = np.sign(phi)
    cross = np.where(sgn[:-1] * sgn[1:] <= 0)[0]
    if len(cross):
        i = cross[np.argmin(np.abs(phi[cross]))]
        t = -phi[i] / (phi[i+1] - phi[i] + 1e-15)
        f0 = f[i] + t * (f[i+1] - f[i])
    else:
        f0 = f[np.argmin(np.abs(phi))]
    x = f / f0
    y = phi / np.pi
    return x, y, f0

x3, y3, f03 = normalize_phase(f3, phi3)
x6, y6, f06 = normalize_phase(f6, phi6)

# --- Относительная погрешность OY (из U и Umax по 5%): sigma_y ≈ 7.07% · |y| ---
ERR_REL = (2 * 0.05**2) ** 0.5
yerr3 = ERR_REL * np.abs(y3)
yerr6 = ERR_REL * np.abs(y6)

# ------------------- ХЕЛПЕРЫ -------------------
def latex_num_or_na(val, fmt="{:.2f}"):
    try:
        if val is not None and np.isfinite(val):
            return fmt.format(val)
    except Exception:
        pass
    return r"\text{н/д}"

# ------------------- МОДЕЛЬ И ПОДГОНКА -------------------
def atan_model_base(x: np.ndarray, Q: float, s: int) -> np.ndarray:
    # Базовая теоретическая форма для ФЧХ второго порядка
    return (1/np.pi) * np.arctan(s * Q * (x - 1/x))

def fit_atan(x: np.ndarray, y: np.ndarray, yerr: np.ndarray | None):
    """
    Сетка по Q и знаку s; a, b — по взвешенному ЛНК.
    Окно подгонки 0.8..1.12 (если точек >= 8).
    «Якорь» верхней полки (m=+0.5) слабым весом.
    Робастный Huber-перевес. 'Пол' ошибок floor=0.05.
    """
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if yerr is not None:
        yerr = yerr[mask]

    win = (x >= 0.8) & (x <= 1.12)
    if np.count_nonzero(win) >= 8:
        x = x[win];  y = y[win]
        if yerr is not None:
            yerr = yerr[win]

    if yerr is None:
        w0 = np.ones_like(y)
    else:
        floor = 0.05
        ye_eff = np.where(np.isfinite(yerr), np.maximum(yerr, floor), floor)
        w0 = 1.0 / (ye_eff ** 2)

    # якорь верхней асимптоты
    left_mask = (x <= 0.92)
    use_anchor = np.count_nonzero(left_mask) >= 4
    if use_anchor:
        y_left = float(np.median(y[left_mask]))
        m_anchor = 0.5
        w_anchor = float(np.median(w0))

    Q_grid = np.linspace(1.0, 60.0, 400)
    best = None
    for s in (+1, -1):
        for Q in Q_grid:
            m = atan_model_base(x, Q, s)

            # 1-й проход
            A = np.vstack([m, np.ones_like(m)]).T
            w = w0.copy()
            if use_anchor:
                A = np.vstack([A, [m_anchor, 1.0]])
                y_aug = np.append(y, y_left)
                w_aug = np.append(w, w_anchor)
            else:
                y_aug, w_aug = y, w

            sw = np.sqrt(w_aug)
            Aw = A * sw[:, None]
            yw = y_aug * sw
            theta, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
            a, b = float(theta[0]), float(theta[1])

            # Робастный шаг (только по реальным точкам)
            resid = (a * m + b) - y
            k = 2 * 0.05
            hub = np.where(np.abs(resid) <= k, 1.0, k / (np.abs(resid) + 1e-15))
            w2 = w0 * hub
            if use_anchor:
                w2 = np.append(w2, w_anchor)

            # 2-й проход
            sw = np.sqrt(w2)
            Aw = A * sw[:, None]
            yw = (np.append(y, y_left) if use_anchor else y) * sw
            theta, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
            a, b = float(theta[0]), float(theta[1])

            # качество по реальным точкам
            y_pred = a * m + b
            sse = np.sum(w0 * ((y_pred - y) ** 2))
            if (best is None) or (sse < best[0]):
                best = (sse, Q, s, a, b)

    _, Qb, sb, ab, bb = best
    return Qb, sb, ab, bb

def crossings_from_model(Q: float, s: int, a: float, b: float,
                         x_data: np.ndarray | None = None,
                         levels=(+0.25, -0.25)):
    """Ищем x, где a*atan(s*Q*(x-1/x))/pi + b = level. Адаптивные границы по данным."""
    def y_model(x):
        return a * (1/np.pi) * np.arctan(s * Q * (x - 1/x)) + b

    if x_data is not None and np.isfinite(x_data).any():
        xmin = float(np.nanmin(x_data))
        xmax = float(np.nanmax(x_data))
    else:
        xmin, xmax = 0.6, 1.4

    L_left  = max(0.5, xmin * 0.95)
    R_left  = min(1.0 - 1e-4, 1.0 - 1e-6)
    L_right = max(1.0 + 1e-6, 1.0 + 1e-4)
    R_right = min(2.0, xmax * 1.05)

    def bisection(lev, L, R, tries=60):
        fL = y_model(L) - lev
        fR = y_model(R) - lev
        expand = 0
        while fL * fR > 0 and expand < 20:
            L = max(0.2, L * 0.9)
            R = min(5.0, R * 1.1)
            fL = y_model(L) - lev
            fR = y_model(R) - lev
            expand += 1
        if fL * fR > 0:
            return np.nan
        for _ in range(tries):
            M = 0.5 * (L + R)
            fM = y_model(M) - lev
            if fL * fM <= 0:
                R, fR = M, fM
            else:
                L, fL = M, fM
        return 0.5 * (L + R)

    xs = []
    for lev in levels:
        xL = bisection(lev, L_left, R_left)
        xs.append(xL)
        xR = bisection(lev, L_right, R_right)
        xs.append(xR)
    return xs  # [xL(+0.25), xR(+0.25), xL(-0.25), xR(-0.25)]

# ------------------- ОБЪЕДИНЁННЫЙ ГРАФИК -------------------
def make_one_plot_both():
    # Подгонка для обеих серий
    Q3, s3, a3, b3 = fit_atan(x3, y3, yerr3)
    Q6, s6, a6, b6 = fit_atan(x6, y6, yerr6)
    Qfit3 = abs(a3 * Q3)
    Qfit6 = abs(a6 * Q6)

    # Гладкие линии
    xx3 = np.linspace(np.nanmin(x3), np.nanmax(x3), 1200)
    yy3 = a3 * (1/np.pi) * np.arctan(s3 * Q3 * (xx3 - 1/xx3)) + b3
    xx6 = np.linspace(np.nanmin(x6), np.nanmax(x6), 1200)
    yy6 = a6 * (1/np.pi) * np.arctan(s6 * Q6 * (xx6 - 1/xx6)) + b6

    # Пересечения по методике: xL на +0.25 (слева), xR на -0.25 (справа)
    xL3p, xR3p, xL3m, xR3m = crossings_from_model(Q3, s3, a3, b3, x_data=x3)
    xL3 = xL3p if np.isfinite(xL3p) else np.nan
    xR3 = xR3m if np.isfinite(xR3m) else np.nan
    Qdx3 = 1.0 / (xR3 - xL3) if (np.isfinite(xL3) and np.isfinite(xR3) and xR3 > xL3) else np.nan

    xL6p, xR6p, xL6m, xR6m = crossings_from_model(Q6, s6, a6, b6, x_data=x6)
    xL6 = xL6p if np.isfinite(xL6p) else np.nan
    xR6 = xR6m if np.isfinite(xR6m) else np.nan
    Qdx6 = 1.0 / (xR6 - xL6) if (np.isfinite(xL6) and np.isfinite(xR6) and xR6 > xL6) else np.nan

    # Консоль
    print("=== Итоги (единый график) ===")
    def rep(tag, f0, xL, xR, Qfit, Qdx):
        print(f"{tag}: f0={f0:.6f} кГц; xL={latex_num_or_na(xL, '{:.6f}')}, "
              f"xR={latex_num_or_na(xR, '{:.6f}')}; "
              f"Q_fit≈{latex_num_or_na(Qfit)}, Q_Δx≈{latex_num_or_na(Qdx)}")
    rep(name3, f03, xL3, xR3, Qfit3, Qdx3)
    rep(name6, f06, xL6, xR6, Qfit6, Qdx6)

    # График
    fig, ax = plt.subplots(figsize=(8, 6))
    # линии
    ax.plot(xx3, yy3, color='red',         lw=1.8, label='_nolegend_')
    ax.plot(xx6, yy6, color='ForestGreen', lw=1.8, label='_nolegend_')
    # точки (обе серии одним стилем, как требовано)
    ax.errorbar(x3, y3, yerr=yerr3, fmt='o', color='blue', ecolor='black', capsize=3, label='_nolegend_')
    ax.errorbar(x6, y6, yerr=yerr6, fmt='o', color='blue', ecolor='black', capsize=3, label='_nolegend_')

    # уровни
    ax.axhline(+0.25, color='gray', lw=1, ls='--')
    ax.axhline(-0.25, color='gray', lw=1, ls='--')

    # вертикали (только если найдены обе точки)
    if np.isfinite(xL3) and np.isfinite(xR3) and xR3 > xL3:
        ax.vlines([xL3, xR3], -0.6, 0.6, colors='red',         linestyles=':', lw=1)
    if np.isfinite(xL6) and np.isfinite(xR6) and xR6 > xL6:
        ax.vlines([xL6, xR6], -0.6, 0.6, colors='ForestGreen', linestyles=':', lw=1)

    # оформление
    ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
    ax.set_xlabel(r"$x = f/f_{0n}$")
    ax.set_ylabel(r"$y = \varphi_U/\pi$")
    ax.set_title(r"Нормированные фазово-частотные характеристики")
    ax.grid(True)

    # центрирование по x=1
    xmin = np.nanmin(np.concatenate([x3, x6]))
    xmax = np.nanmax(np.concatenate([x3, x6]))
    r = max(1 - xmin, xmax - 1.0)
    ax.set_xlim(1 - r * 1.10, 1 + r * 1.10)

    # y-пределы
    ymin = np.nanmin(np.concatenate([y3, y6, yy3, yy6]))
    ymax = np.nanmax(np.concatenate([y3, y6, yy3, yy6]))
    ax.set_ylim(ymin - 0.1*(ymax - ymin), ymax + 0.1*(ymax - ymin))

    # легенда снизу внутри
    from matplotlib.lines import Line2D
    leg = [
        Line2D([0],[0], color='red', lw=2,
               label=rf"{name3}: {C_text(name3)}; $f_0={f03:.3f}$ кГц; "
                     rf"$Q_\mathrm{{fit}}\approx\,{latex_num_or_na(Qfit3)}$; "
                     rf"$Q_{{\Delta x}}\approx\,{latex_num_or_na(Qdx3)}$"),
        Line2D([0],[0], color='ForestGreen', lw=2,
               label=rf"{name6}: {C_text(name6)}; $f_0={f06:.3f}$ кГц; "
                     rf"$Q_\mathrm{{fit}}\approx\,{latex_num_or_na(Qfit6)}$; "
                     rf"$Q_{{\Delta x}}\approx\,{latex_num_or_na(Qdx6)}$"),
        Line2D([0],[0], marker='o', color='none', markerfacecolor='blue', markeredgecolor='blue',
               label=rf"Экспериментальные точки (погр. по OY {ERR_REL*100:.1f}%)"),
        Line2D([0],[0], color='gray', lw=1, ls='--', label=r"Уровни $y=\pm 0.25$"),
    ]
    ax.legend(handles=leg, loc='lower center', bbox_to_anchor=(0.38, 0.03), frameon=True)

    out = "plot_p14.pdf"
    plt.savefig(out)
    try:
        os.startfile(out)  # type: ignore[attr-defined]
    except Exception:
        pass

# ------------------- Запуск -------------------
if __name__ == "__main__":
    make_one_plot_both()
