# -*- coding: utf-8 -*-
"""
一阶偏微分方程的特征线法：沿轨迹把 PDE 降成 ODE
（苏剑林《一阶偏微分方程的特征线法》 https://spaces.ac.cn/archives/4718）

拟线性方程  a(x,u)·∇u = b(x,u)  在特征线 x(s) 上满足
    dx/ds = a(x,u),   du/ds = b(x,u),
于是未知函数 u 沿每条特征线只依赖一个参数，PDE 变成 ODE，初值沿特征线传播。
本脚本核验两个例子：
  1) u_t + x u_x = u^2, u(x,0)=f(x) 的解析解 u=f(xe^{-t})/(1-t f(xe^{-t}))；
     用 RK4 积分特征方程，与解析解逐点比较。
  2) 无粘 Burgers 方程 u_t + u u_x = 0, u(x,0)=-tanh(x)：
     特征线 x=x0+f(x0)t、u=f(x0)；t_b=1 时特征线相交（经典解破裂），
     在 t<t_b 与 Godunov 有限体积解比较，并检查一阶收敛与多值现象。
运行：python ch10_characteristics.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(4718)
out_dir = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 1. 文章中的例子：u_t + x u_x = u^2
# ----------------------------------------------------------------------
print("=== 例 1：u_t + x u_x = u^2，u(x,0)=f(x) ===")


def f1(x):
    return 0.3 * np.exp(-x ** 2)


def u_exact(x0, t):
    fv = f1(x0)
    return fv / (1.0 - t * fv)


def rk4_char(x0, t_end, n=400):
    """积分 dx/dt=x, du/dt=u^2，返回终点 (x,u)。"""
    x, u = x0, f1(x0)
    h = t_end / n
    for _ in range(n):
        k1x, k1u = x, u ** 2
        k2x, k2u = x + 0.5 * h * k1x, (u + 0.5 * h * k1u) ** 2
        k3x, k3u = x + 0.5 * h * k2x, (u + 0.5 * h * k2u) ** 2
        k4x, k4u = x + h * k3x, (u + h * k3u) ** 2
        x += h * (k1x + 2 * k2x + 2 * k3x + k4x) / 6.0
        u += h * (k1u + 2 * k2u + 2 * k3u + k4u) / 6.0
    return x, u


x0s = np.linspace(-2.5, 2.5, 41)
T1 = 1.5
err1 = []
for x0 in x0s:
    xe, ue = rk4_char(x0, T1)
    err1.append(abs(ue - u_exact(x0, T1)))
err1 = np.array(err1)
print("t=%.1f：RK4 特征线与解析解的最大误差 %.3e，均值 %.3e"
      % (T1, err1.max(), err1.mean()))
print("特征线 x(t)=x0*e^t：x0=1 在 t=1.5 时 x=%.6f（解析 %.6f）"
      % (rk4_char(1.0, T1)[0], np.exp(1.5)))

# ----------------------------------------------------------------------
# 2. 无粘 Burgers：u_t + u u_x = 0
# ----------------------------------------------------------------------
print("\n=== 例 2：Burgers 方程 u_t + u u_x = 0，u(x,0)=-tanh(x) ===")


def f2(x):
    return -np.tanh(x)


def df2(x):
    return -1.0 / np.cosh(x) ** 2


def x_of_x0(x0, t):
    return x0 + f2(x0) * t


def godunov_flux(a, b):
    """凸通量 f(u)=u^2/2 的 Godunov 数值通量。"""
    a = np.asarray(a)
    b = np.asarray(b)
    out = np.empty_like(a)
    shock = a >= b
    out[shock] = np.maximum(0.5 * a[shock] ** 2, 0.5 * b[shock] ** 2)
    rare = ~shock
    sonic = rare & (a <= 0) & (b >= 0)
    out[sonic] = 0.0
    other = rare & ~sonic
    out[other] = np.minimum(0.5 * a[other] ** 2, 0.5 * b[other] ** 2)
    return out


def burgers_fv(N, t_end=0.4, cfl=0.4):
    x = np.linspace(-6.0, 6.0, N)
    dx = x[1] - x[0]
    u = f2(x)
    t = 0.0
    while t < t_end:
        dt = cfl * dx / max(np.max(np.abs(u)), 1e-12)
        dt = min(dt, t_end - t)
        F = np.concatenate(([godunov_flux(u[:1], u[:1])[0]],
                            godunov_flux(u[:-1], u[1:]),
                            [godunov_flux(u[-1:], u[-1:])[0]]))
        u_new = u - dt / dx * (F[1:] - F[:-1])
        # 边界用初值（波在 t<=0.4 内到不了）
        u_new[0] = f2(-6.0)
        u_new[-1] = f2(6.0)
        u = u_new
        t += dt
    return x, u


def u_char_at(x, t):
    """由 x=x0+f(x0)t 反解 x0，再取 u=f(x0)。"""
    lo = np.full_like(x, -6.0)
    hi = np.full_like(x, 6.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        val = x_of_x0(mid, t) - x
        pos = val < 0
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    return f2(0.5 * (lo + hi))


print("破裂时间 t_b = 1/max(-f'(x)) = %.6f" % (1.0 / np.max(-df2(np.linspace(-3, 3, 2001)))))
for t in (0.5, 0.9, 1.0):
    jac = 1.0 + df2(np.linspace(-4, 4, 40001)) * t
    print("t=%.1f：min dx/dx0 = %.6f" % (t, jac.min()))

errs = []
Ns = [200, 400, 800]
for N in Ns:
    x, un = burgers_fv(N)
    ua = u_char_at(x, 0.4)
    m = (x > -5.5) & (x < 5.5)
    errs.append(np.max(np.abs(un[m] - ua[m])))
errs = np.array(errs)
print("t=0.4 的最大误差：N=200/400/800 -> %.5f / %.5f / %.5f"
      % tuple(errs))
order = np.polyfit(np.log(12.0 / (np.array(Ns) - 1)), np.log(errs), 1)[0]
print("log-log 收敛阶 = %.3f（一阶格式理论 1）" % order)

# 特征线相交：t>1 时 x(x0) 不再单调，同一 x 有多个 x0
for t in (0.8, 1.2):
    x0g = np.linspace(-3, 3, 200001)
    gv = x_of_x0(x0g, t)
    roots = int(np.sum(((gv[:-1] < 0) & (gv[1:] >= 0))
                       | ((gv[:-1] > 0) & (gv[1:] <= 0))))
    print("t=%.1f：x=0 处的特征线根数 = %d" % (t, roots))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

ax = axes[0]
tt = np.linspace(0, 1.15, 200)
for x0 in np.linspace(-2.4, 2.4, 17):
    ax.plot(x_of_x0(x0, tt), tt, lw=1.2, color="#4C72B0", alpha=0.75)
ax.axhline(1.0, color="#C44E52", ls="--", lw=1.5)
ax.plot(0.0, 1.0, "o", ms=6, color="#C44E52")
ax.text(-5.2, 1.06, r"$t_b=1$：特征线相交", color="#C44E52", fontsize=9)
ax.set_xlim(-5.5, 5.5)
ax.set_ylim(0, 1.15)
ax.set_xlabel("x")
ax.set_ylabel("t")
ax.set_title("Burgers 的特征线在 $t=1$ 汇聚")

ax = axes[1]
x0p = np.linspace(-4, 4, 800)
for t, c in ((0.0, "black"), (0.4, "#4C72B0"), (0.8, "#55A868")):
    ax.plot(x_of_x0(x0p, t), f2(x0p), lw=2, color=c, label=r"$t=%.1f$" % t)
x, un = burgers_fv(800)
ax.plot(x[::20], un[::20], "o", ms=2.5, color="#C44E52", label="Godunov $t=0.4$")
ax.set_xlim(-5, 5)
ax.set_xlabel("x")
ax.set_ylabel("u")
ax.set_title("初值沿特征线传播")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
ax.loglog(12.0 / (np.array(Ns) - 1), errs, "o-", lw=2, color="#8172B3")
ref = errs[0] * (12.0 / (np.array(Ns) - 1)) / (12.0 / (Ns[0] - 1))
ax.loglog(12.0 / (np.array(Ns) - 1), ref, "--", lw=1.2, color="black",
          label="一阶参考")
ax.set_xlabel(r"$\Delta x$")
ax.set_ylabel("最大误差")
ax.set_title("收敛阶 %.2f" % order)
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
fmt = FuncFormatter(lambda v, p: "%g" % v)
ax.xaxis.set_major_formatter(fmt)
ax.xaxis.set_minor_formatter(fmt)
ax.yaxis.set_major_formatter(fmt)
ax.yaxis.set_minor_formatter(fmt)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_05_10_characteristics.png"),
            dpi=150, bbox_inches="tight")
print("\n图已保存：fig_05_10_characteristics.png")
