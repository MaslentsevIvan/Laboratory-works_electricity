# -*- coding: utf-8 -*-
# Векторная диаграмма RLC (резонанс) — pgf + LuaLaTeX
# Сетка серая, оси/подписи чёрные; Re/Im вне поля; U = k_U·|I0|; |I0|=1.

import math
import numpy as np
import matplotlib as mpl

mpl.use("pgf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MultipleLocator

# ---------- LaTeX/PGF ----------
mpl.rcParams.update({
    "pgf.texsystem": "lualatex",
    "font.family": "serif",
    "text.usetex": True,
    "pgf.rcfonts": False,
    "pgf.preamble": "\n".join([
        r"\usepackage{fontspec}",
        r"\usepackage{amsmath}",
        r"\usepackage{polyglossia}",
        r"\setmainlanguage{russian}",
        r"\newfontfamily\russianfont{CMU Serif}",
        r"\usepackage[dvipsnames]{xcolor}",
    ]),
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
})

# ---------- Данные ----------
U = 0.3575        # В
Z_res = 1124.414  # Ом
Q = 11.58935
k_U = 3.0         # длина U в единицах |I0|

# Углы (рад)
phi_C =  math.pi/2 - 1.0/Q
phi_L = -math.pi/2 + 1.0/Q
phi_U = -1.0/Q

# Углы в градусах (для подписей)
phi_C_deg = phi_C * 180 / math.pi
phi_L_deg = phi_L * 180 / math.pi
phi_U_deg = phi_U * 180 / math.pi


# Нормировка длин (масштаб токов)
I0_len = 1.0
Ibranch_len = Q
U_len = k_U * 1.0

# Анизотропия осей: x в 2 раза крупнее y
SX, SY = 2.0, 1.0

def to_xy(length: float, phi: float):
    return SX * length * math.cos(phi), SY * length * math.sin(phi)

p_I0 = to_xy(I0_len,      0.0)
p_IC = to_xy(Ibranch_len, phi_C)
p_IL = to_xy(Ibranch_len, phi_L)
p_U  = to_xy(U_len,       phi_U)

# Числа для «шапки»
I0_A   = U / Z_res
I0_mA  = I0_A * 1e3
Ibr_mA = Q * I0_mA

# --------- параметры смещения подписей ----------
LABEL_ALONG = 0.18   # вдоль вектора (в долях длины)
LABEL_ORTHO = 0.08   # перпендикулярно вектору (в долях длины)
I0_LABEL_RAISE = 0.28  # ДОП. поднять подпись I0 по нормали вверх (в долях длины)

# ---------- Построение ----------
fig, ax = plt.subplots(figsize=(9.6, 9.6))

def draw_arrow_and_label(p, label, color, lw=2.8, fz=18, extra_raise=0.0):
    r"""Стрелка + подпись \overrightarrow{}; extra_raise — доп. подъём по нормали."""
    x, y = p
    L = max((x*x + y*y) ** 0.5, 1e-9)
    ax.arrow(0, 0, x, y,
             length_includes_head=True,
             head_width=0.06 * L,
             head_length=0.12 * L,
             linewidth=lw, color=color)
    # базовое смещение
    ux, uy = x / L, y / L
    px, py = -uy, ux
    dx = LABEL_ALONG * L * ux + LABEL_ORTHO * L * px
    dy = LABEL_ALONG * L * uy + LABEL_ORTHO * L * py
    # доп. подъём по нормали
    dx += extra_raise * L * px
    dy += extra_raise * L * py
    ax.text(x + dx, y + dy, label, ha="center", va="center",
            fontsize=fz, color=color)

# Границы
xs = [p_I0[0], p_IC[0], p_IL[0], p_U[0]]
ys = [p_I0[1], p_IC[1], p_IL[1], p_U[1]]
m = 1.30 * max(max(abs(min(xs)), abs(max(xs))),
               max(abs(min(ys)), abs(max(ys))), 1.0)
ax.set_xlim(-m, m)
ax.set_ylim(-m, m)
ax.set_aspect("equal", adjustable="box")

# Сетка (серые линии), подписи осей и стрелки — чёрные
major_step = max(1.0, round(m / 5.0))
minor_step = major_step / 2.0
ax.xaxis.set_major_locator(MultipleLocator(major_step))
ax.yaxis.set_major_locator(MultipleLocator(major_step))
ax.xaxis.set_minor_locator(MultipleLocator(minor_step))
ax.yaxis.set_minor_locator(MultipleLocator(minor_step))
ax.set_axisbelow(True)
ax.grid(True, which="major", linestyle="-", linewidth=0.7, color="0.70")
ax.grid(True, which="minor", linestyle=":", linewidth=0.5, color="0.85")

# Оси (тонкие чёрные линии)
ax.annotate("", xy=( m*1.02, 0), xytext=(-m*1.02, 0),
            arrowprops=dict(arrowstyle="-", linewidth=1.2, color="black"))
ax.annotate("", xy=(0,  m*1.02), xytext=(0, -m*1.02),
            arrowprops=dict(arrowstyle="-", linewidth=1.2, color="black"))

# Подписи Re/Im — привязаны к системе координат осей (чтоб не «задевали»)
ax.text(1.03, 0.50, r"$\Re$", transform=ax.transAxes, ha="left",  va="center",
        fontsize=16, color="black")
ax.text(0.50, 1.03, r"$\Im$", transform=ax.transAxes, ha="center", va="bottom",
        fontsize=16, color="black")  # было 1.03 → поднял до 1.05

# Векторы (цвета сдержанные), I0 дополнительно поднят по нормали
draw_arrow_and_label(p_I0, r"$\overrightarrow{I_0}$", color="black",       extra_raise=I0_LABEL_RAISE)
draw_arrow_and_label(p_IC, r"$\overrightarrow{I_C}$", color="ForestGreen")
draw_arrow_and_label(p_IL, r"$\overrightarrow{I_L}$", color="Maroon")
draw_arrow_and_label(p_U,  r"$\overrightarrow{U}$",   color="Navy")

# «Шапка»
title_text = (
    r"$I_0=\dfrac{U}{Z_{\mathrm{res}}},\; |I_C|=|I_L|=Q\,I_0,\; "
    r"\varphi_C\simeq \tfrac{\pi}{2}-\tfrac{1}{Q},\; "
    r"\varphi_L\simeq -\tfrac{\pi}{2}+\tfrac{1}{Q},\; "
    r"\varphi_U\simeq -\tfrac{1}{Q}$"
    "\n"
    rf"$U={U:.2f}\,\mathrm{{V}},\; Z_{{\mathrm{{res}}}}={Z_res:.0f}\,\Omega,\; Q={Q:.1f}$"
    "\n"
    rf"$I_0={I0_mA:.2f}\,\mathrm{{mA}},\; |I_C|=|I_L|={Ibr_mA:.2f}\,\mathrm{{mA}},\; "
    rf"\varphi_C={phi_C_deg:.1f}^\circ,\; \varphi_L={phi_L_deg:.1f}^\circ,\; \varphi_U={phi_U_deg:.1f}^\circ$"
    "\n"
    "\n"
)
ax.set_title(title_text, color="black", pad=14)

# Низ: понятная нормировка
fig.text(0.5, 0.030,
         rf"\textbf{{Нормировка:}} $|I_0|\equiv 1$ (масштаб по токам), $I_0\approx{I0_mA:.2f}\,\mathrm{{mA}}$.",
         ha="center", va="bottom", fontsize=12, color="black")
fig.text(0.5, 0.012,
         rf"\textbf{{Вектор напряжения:}} $U$ изображён длиной $k_U\cdot|I_0|$ при $k_U={k_U:.1f}$.",
         ha="center", va="bottom", fontsize=12, color="black")

plt.tight_layout(rect=(0.07, 0.06, 0.94, 0.96))
plt.savefig("vector_diagram_pgf.pdf", dpi=300)
# plt.savefig("vector_diagram_pgf.pdf")
# plt.show()