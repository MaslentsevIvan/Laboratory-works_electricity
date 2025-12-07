# -*- coding: utf-8 -*-
# Построение графика R_l(f) для пункта 15 из Excel-файла "Пункт 15.xlsx"
# Условия: PGF/LaTeX-бэкенд, CMU Serif, polyglossia (русские подписи),
# точки — синие кружки с чёрными погрешностями, прямая среднего — красная,
# научная нотация осей, «белое окно» СВЕРХУ (снизу ничего нет), plot_pgf.pdf.

import math
import os
from decimal import Decimal, getcontext, ROUND_HALF_UP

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
        r'\usepackage[dvipsnames]{xcolor}'
    ])
})

# Высокая точность для десятичной арифметики
getcontext().prec = 50


# ------------------- ВСПОМОГАТЕЛЬНЫЕ ДЕСЯТИЧНЫЕ ОПЕРАЦИИ -------------------
def _as_dec(x) -> Decimal:
    return Decimal(str(x))


def _round_sig_dec(d: Decimal, sig: int) -> Decimal:
    """Округление Decimal до sig значащих цифр по ROUND_HALF_UP."""
    if d.is_zero():
        return Decimal(0)
    e = d.adjusted()  # floor(log10(|d|))
    quantum = Decimal(1).scaleb(e - sig + 1)  # 10^(e - sig + 1)
    return d.quantize(quantum, rounding=ROUND_HALF_UP)


def _mantissa_exponent(d: Decimal) -> tuple[Decimal, int]:
    """d = m * 10^e, где 1 <= |m| < 10 (для |d|>0)."""
    if d.is_zero():
        return Decimal(0), 0
    e = d.adjusted()
    m = d.scaleb(-e)  # d / 10^e
    return m, e


# ------------------- ФИЗИЧЕСКОЕ ОКРУГЛЕНИЕ (КОМПОНЕНТЫ) -------------------
def phys_round_components(value: float, error: float):
    """
    Округляет (value ± error) по «физическим» правилам и возвращает:
      - строку мантиссы значения,
      - строку мантиссы ошибки,
      - общий порядок (int) для вынесения в 10^e или None.
    """
    if not math.isfinite(value) or not math.isfinite(error):
        raise ValueError("value/error must be finite numbers")

    v = _as_dec(value)
    s = abs(_as_dec(error))

    if s.is_zero():
        return f"{value:.3f}", "0.000", None

    # 1) Предокругление ошибки до 1 значащей
    s1 = _round_sig_dec(s, 1)
    m1, e1 = _mantissa_exponent(s1)

    # 2) Правило 1–2 значащих цифр для ошибки
    digits = 2 if int(m1) in (1, 2) else 1

    # 3) Финальная ошибка
    s_final = _round_sig_dec(s, digits)
    m_s, e_s = _mantissa_exponent(s_final)

    # 4) Округляем значение к квантуму ошибки
    quantum = Decimal(1).scaleb(e_s - digits + 1)
    v_final = v.quantize(quantum, rounding=ROUND_HALF_UP)

    # 5) Научная запись при |e_s| >= 3
    use_sci = abs(e_s) >= 3
    dec_places = digits - 1

    if use_sci:
        m_v = v_final.scaleb(-e_s)
        if m_v.copy_abs() >= Decimal(10):
            m_v = (m_v / Decimal(10)).quantize(Decimal(1).scaleb(-dec_places), rounding=ROUND_HALF_UP)
            m_s = (m_s / Decimal(10)).quantize(Decimal(1).scaleb(-dec_places), rounding=ROUND_HALF_UP)
            e_out = e_s + 1
        else:
            m_v = m_v.quantize(Decimal(1).scaleb(-dec_places), rounding=ROUND_HALF_UP)
            m_s = m_s.quantize(Decimal(1).scaleb(-dec_places), rounding=ROUND_HALF_UP)
            e_out = e_s
        return f"{m_v:.{dec_places}f}", f"{m_s:.{dec_places}f}", int(e_out)

    dec_places_plain = max(0, -e_s + (digits - 1))
    return f"{v_final:.{dec_places_plain}f}", f"{s_final:.{dec_places_plain}f}", None


def format_param_with_common_exponent(value: float, error: float) -> str:
    """Готовая LaTeX-строка: '(m ± s)×10^{e}' или 'v ± s'."""
    val_s, err_s, exp = phys_round_components(value, error)
    if exp is None:
        return rf"{val_s} \pm {err_s}"
    return rf"({val_s} \pm {err_s})\times 10^{{{exp}}}"


# ------------------- ЧТЕНИЕ ДАННЫХ ИЗ EXCEL -------------------
xlsx_path = "Пункт 15.xlsx"  # скорректируйте путь при необходимости
sheets = pd.read_excel(xlsx_path, sheet_name=None, header=None)

def _find_numeric_cols_and_meta(df: pd.DataFrame):
    """Ищем: f (частота), R_l, sigma_R_l (для точек) и 'Случайная погрешность' среднего из нижнего блока."""
    # 1) найти строку заголовков
    header_row_idx = None
    for i in range(min(20, len(df))):
        row = df.iloc[i]
        if row.notna().sum() >= 2 and any(isinstance(x, str) for x in row.tolist()):
            header_row_idx = i
            break
    if header_row_idx is not None:
        df2 = df.iloc[header_row_idx+1:].copy()
        df2.columns = df.iloc[header_row_idx].astype(str).str.strip()
    else:
        df2 = df.iloc[1:].copy()
        df2.columns = df.iloc[0].astype(str).str.strip()

    # 2) нормализовать имена
    norm_cols = {c: str(c).strip().lower().replace(' ', '').replace('\n', '') for c in df2.columns}
    df2 = df2.rename(columns=norm_cols)

    # 3) выбрать столбцы
    freq_keys = ['f', 'f0', 'f0n', 'f0,кгц', 'f0кгц', 'частота', 'nu', 'freq', 'frequency']
    r_keys    = ['rl', 'r_l', 'rл', 'rл,ом', 'r(ом)', 'r', 'rload', 'rнагрузки', 'сопротивлениенагрузки', 'сопротивление']
    sig_keys  = ['σr', 'sigmar', 'dr', 'δr', 'sr', 'погрешностьr', 'погрешностьrl', 'сигмarl', 'sigmarl', '/sigmarl,ом']

    def pick(col_keys):
        for k in col_keys:
            for c in df2.columns:
                if k in c:
                    s = pd.to_numeric(df2[c], errors='coerce')
                    if s.notna().sum() >= 3:
                        return s
        return None

    f_col = pick(freq_keys)
    r_col = pick(r_keys)
    s_col = pick(sig_keys)

    # 4) попытаться извлечь «Случайную погрешность» из нижнего блока таблицы
    random_sigma_mean = None
    try:
        # ищем в исходном df строку, где в ЛЮБОЙ ячейке есть фраза
        mask = df.applymap(lambda x: isinstance(x, str) and 'Случайная погрешность' in x).any(axis=1)
        rows = df[mask]
        if not rows.empty:
            row_idx = rows.index[0]
            # берём ближайшее правее числовое значение в этой строке (или ниже в той же колонке)
            row_vals = df.loc[row_idx].tolist()
            num = None
            for v in row_vals:
                try:
                    vv = float(v)
                    if math.isfinite(vv):
                        num = vv
                        break
                except Exception:
                    pass
            if num is None and row_idx + 1 < len(df):
                # попробовать строку ниже
                for v in df.loc[row_idx + 1].tolist():
                    try:
                        vv = float(v)
                        if math.isfinite(vv):
                            num = vv
                            break
                    except Exception:
                        pass
            if num is not None:
                random_sigma_mean = float(num)
    except Exception:
        pass

    # 5) подготовить массивы
    if f_col is None or r_col is None:
        return None, None, None, None, None

    # обрезаем до общей длины
    n = min(f_col.dropna().shape[0], r_col.dropna().shape[0])
    f_vals = pd.to_numeric(f_col.dropna().iloc[:n], errors='coerce').to_numpy(dtype=float)
    r_vals = pd.to_numeric(r_col.dropna().iloc[:n], errors='coerce').to_numpy(dtype=float)
    s_vals = None
    if s_col is not None:
        s_vals = pd.to_numeric(s_col.dropna().iloc[:n], errors='coerce').to_numpy(dtype=float)

    # детект единиц частоты: если в заголовке встречается "кГц", умножаем на 1e3 и помечаем Гц
    header_text_joined = " ".join(map(str, df2.columns))
    freq_in_khz = ('кгц' in header_text_joined.lower()) or ('khz' in header_text_joined.lower())
    return f_vals, r_vals, s_vals, random_sigma_mean, freq_in_khz


# --- извлекаем с любого листа ---
x_vals = y_vals = sigma_y = None
sigma_R_mean_from_table = None
freq_in_khz = False

for _, df in sheets.items():
    res = _find_numeric_cols_and_meta(df)
    if res[0] is not None:
        x_vals, y_vals, sigma_y, sigma_R_mean_from_table, freq_in_khz = res
        break

if x_vals is None or y_vals is None:
    raise RuntimeError("Не удалось найти столбцы частоты и R_l в файле. Проверь заголовки таблицы.")

# если частота была в кГц — переводим в Гц (для научной нотации и подписи оси)
if freq_in_khz:
    x_vals = x_vals * 1e3

# если для точек нет явных σ — аккуратно оценим их, но это НЕ влияет на σ среднего (она берётся из таблицы!)
if sigma_y is None:
    diffs = np.diff(np.sort(np.unique(np.round(y_vals, 6))))
    step = diffs.min() if diffs.size else 0.0
    est = max(step / 2.0, 0.01 * np.mean(np.abs(y_vals)))
    sigma_y = np.full_like(y_vals, fill_value=est, dtype=float)

# Отсортируем по частоте
idx = np.argsort(x_vals)
x_vals = x_vals[idx]
y_vals = y_vals[idx]
sigma_y = sigma_y[idx]

# ------------------- ТОЛЬКО ПРЯМАЯ СРЕДНЕГО -------------------
# σ⟨R_l⟩ берём ИЗ ТАБЛИЦЫ, если найдено; иначе считаем по весам как fallback.
if sigma_R_mean_from_table is not None and math.isfinite(sigma_R_mean_from_table):
    R_mean = float(np.average(y_vals))  # среднее обычное, чтобы не «пересчитать» чужую σ
    sigma_R_mean = float(sigma_R_mean_from_table)
else:
    # fallback: весовое среднее и его σ
    w = 1.0 / np.where(sigma_y > 0, sigma_y**2, 1.0)
    R_mean = float(np.average(y_vals, weights=w))
    sigma_R_mean = float(math.sqrt(1.0 / np.sum(w)))

mean_tex = format_param_with_common_exponent(R_mean, sigma_R_mean)

# шапка (ТОЛЬКО СВЕРХУ)
header_lines = [
    r"{\color{blue}\large $\bullet$}\, Эксперимент",
    r"{\color{red}\rule[0.5ex]{0.5cm}{1pt}}\," + r"Прямая среднего: $y=\langle R_l\rangle$",
    rf"$\langle R_l\rangle = {mean_tex}$",
]
header_text = "\n".join(header_lines)

# координаты для линии ⟨R_l⟩
x_for_line = np.linspace(x_vals.min(), x_vals.max(), 300)
y_mean_line = np.full_like(x_for_line, R_mean)

# ------------------- ПОСТРОЕНИЕ ГРАФИКА -------------------
plt.figure(figsize=(8, 6))

# точки с погрешностями
plt.errorbar(x_vals, y_vals, yerr=sigma_y, fmt='o', color='blue',
             ecolor='black', capsize=3)

# красная прямая среднего
plt.plot(x_for_line, y_mean_line, 'r')

# Научная нотация на осях
ax = plt.gca()
ax.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))

# Лимиты с запасом
x_pad = 0.03 * max(x_vals.max() - x_vals.min(), abs(x_vals.max()) or 1.0)
y_pad = 0.08 * max(y_vals.max() - y_vals.min(), abs(y_vals.max()) or 1.0)
plt.xlim(x_vals.min() - x_pad, x_vals.max() + x_pad)
plt.ylim(y_vals.min() - y_pad, y_vals.max() + y_pad)

# подписи, сетка, заголовок
plt.grid(True)
plt.xlabel(r"$f,\ \text{Гц}$")
plt.ylabel(r"$R_\ell,\ \Omega$")   # \Omega — символ Ома; лучше \ell для индекса l
plt.title(r'График зависимости $R_l(f)$', fontsize=12)

# «белое окно» СВЕРХУ (снизу ничего не выводим, легенды нет)
plt.text(0.05, 0.95, header_text, transform=ax.transAxes, ha='left', va='top',
         bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))

# ------------------- СОХРАНЕНИЕ -------------------
output_path = "plot_p15.pdf"
plt.savefig(output_path)

# (необязательно) авто-открытие на Windows
try:
    os.startfile(output_path)  # type: ignore[attr-defined]
except Exception:
    pass
