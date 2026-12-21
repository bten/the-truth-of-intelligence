# -*- coding: utf-8 -*-
"""
第6章 6.83 配套代码：差分方程的摄动法
对 x_{n+1} = x_n + eps*g(x_n)（g(x)=x(1-x)，x0=0.5）做摄动展开
    x_n = x_n^(0) + eps*x_n^(1) + eps^2*x_n^(2) + ...
逐阶求解（每阶都是对 k 求和的一次差分，可直接手算）：
    x_n^(0) = x0
    x_n^(1) = n*g0
    x_n^(2) = g'*g0*n(n-1)/2
（注意 g'' 项乘的是 eps^3，不属于二阶；对 x0=1/2 的 logistic，g'=0，故二阶系数为 0）
并与 mpmath 高精度迭代的原差分方程比较误差阶；再用线性旋转展示长期项。
运行：python ch06_difference_perturbation.py
"""
import numpy as np
import mpmath as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---------- 例子：logistic 型 g(x)=x(1-x) ----------
g = lambda x: x * (1.0 - x)
dg = lambda x: 1.0 - 2.0 * x
d2g = lambda x: -2.0
x0 = 0.5
g0, dg0, d2g0 = g(x0), dg(x0), d2g(x0)


def perturb(n, eps):
    """返回零阶/一阶/二阶截断近似。"""
    a0 = np.full_like(n, x0, dtype=float)
    a1 = n * g0
    a2 = dg0 * g0 * n * (n - 1) / 2.0
    return a0, a0 + eps * a1, a0 + eps * a1 + eps ** 2 * a2


# 符号核验：把递推在 sympy 中按 eps 展开到三阶，与手算系数对照
try:
    import sympy as sp
    e = sp.symbols("eps")
    xs = sp.Integer(0) + sp.Rational(1, 2)
    xs = sp.Rational(1, 2)
    for _ in range(10):
        xs = xs + e * (xs * (1 - xs))
    ser = sp.Poly(sp.series(xs, e, 0, 3).removeO(), e)
    c1, c2 = ser.coeff_monomial(e), ser.coeff_monomial(e ** 2)
    print("=== 符号核验（n=10 的 eps 幂级数）===")
    print(f"sympy 给出 eps 系数 = {c1}, 手算 n*g0 = {10*g0}")
    print(f"sympy 给出 eps^2 系数 = {sp.nsimplify(c2)}, 手算 = {sp.nsimplify(dg0*g0*10*9/2)}")
except ImportError:
    print("未安装 sympy，跳过符号核验")

# ---------- 高精度数值解 ----------
mp.mp.dps = 50


def exact_seq(eps, N):
    x = mp.mpf(x0)
    out = [x]
    for _ in range(N):
        x = x + mp.mpf(eps) * x * (1 - x)
        out.append(x)
    return np.array([float(v) for v in out])


N_chk = 10
eps_list = [0.04, 0.02, 0.01, 0.005, 0.0025]
n_arr = np.arange(N_chk + 1)
rows = []
for eps in eps_list:
    xe = exact_seq(eps, N_chk)
    _, p1, p2 = perturb(n_arr, eps)
    e0 = abs(x0 - xe[N_chk])
    e1 = abs(p1[N_chk] - xe[N_chk])
    e2 = abs(p2[N_chk] - xe[N_chk])
    rows.append((eps, e0, e1, e2))

print(f"\n=== n={N_chk} 处各阶近似与精确解的误差 ===")
print("eps        |零阶|      |一阶|      |二阶|")
for eps, e0, e1, e2 in rows:
    print(f"{eps:8.5f}  {e0:.3e}  {e1:.3e}  {e2:.3e}")

ea = np.array([r[0] for r in rows])
for k, name in [(1, "零阶"), (2, "一阶"), (3, "二阶")]:
    err = np.array([r[k] for r in rows])
    slope = np.polyfit(np.log(ea), np.log(err), 1)[0]
    print(f"{name}误差的经验阶（log-log 斜率）= {slope:.3f}")

# ---------- 长期项：x_{n+1}=x_n+eps*J x_n ----------
print("\n=== 长期项（secular term）：旋转型差分方程 ===")
eps_r = 0.1
for n_osc in [10, 25, 50, 100, 200]:
    exact_r = (1 + eps_r ** 2) ** (n_osc / 2.0)
    first_r = np.hypot(1.0, eps_r * n_osc)                       # |x0 + eps*n*J x0|
    second_r = abs(1 - eps_r ** 2 * n_osc * (n_osc - 1) / 2.0)   # 二阶截断的半径
    print(f"n={n_osc:3d}: 精确={exact_r:.6f}, 一阶={first_r:.6f} "
          f"(相对误差 {abs(first_r-exact_r)/exact_r:7.2%}), 二阶={second_r:.6f} "
          f"(相对误差 {abs(second_r-exact_r)/exact_r:7.2%})")
print(f"有效尺度估计 n ~ 1/eps = {1/eps_r:.0f} 步")

# ---------- 稳定性边界：乘子 1+eps*g'(x*) = 1-eps ----------
print("\n=== 稳定性边界 eps_c = 2 ===")
for eps in [1.9, 2.05]:
    xe = exact_seq(eps, 30)
    print(f"eps={eps}: x_30={xe[-1]:.6f}, |x_n-1| 序列前4项="
          f"{np.round(np.abs(xe[1:5]-1), 6)}, 末5步振幅={np.max(np.abs(xe[-5:]-1)):.6f}")

# ---------- 配图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

ax = axes[0]
eps = 0.05
NN = 40
ns = np.arange(NN + 1)
xe = exact_seq(eps, NN)
p0, p1, p2 = perturb(ns, eps)
ax.plot(ns, xe, "k-", lw=2, label="差分方程精确解")
ax.plot(ns, p0, "--", label="零阶 $x_0$")
ax.plot(ns, p1, "-.", label=r"一阶 $x_0+\epsilon x^{(1)}$")
ax.plot(ns, p2, ":", lw=2, label=r"二阶 $+\epsilon^2 x^{(2)}$")
ax.set_xlabel("步数 n")
ax.set_ylabel("$x_n$")
ax.set_title(r"$\epsilon=0.05$：逐阶逼近")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
for k, lab in [(1, "零阶"), (2, "一阶"), (3, "二阶")]:
    err = np.array([r[k] for r in rows])
    ax.loglog(ea, err, "o-", label=lab)
ax.loglog(ea, 0.4 * ea, "k--", lw=0.8, label="斜率 1")
ax.loglog(ea, 0.4 * ea ** 2, "k:", lw=0.8, label="斜率 2")
ax.loglog(ea, 0.4 * ea ** 3, "k-.", lw=0.8, label="斜率 3")
ax.set_xlabel(r"$\epsilon$")
ax.set_ylabel(f"$n={N_chk}$ 处的误差")
ax.set_title("误差随 $\\epsilon$ 的幂律")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[2]
n_axis = np.arange(1, 201)
exact_r = (1 + eps_r ** 2) ** (n_axis / 2.0)
first_r = np.hypot(1.0, eps_r * n_axis)
second_r = np.abs(1 - eps_r ** 2 * n_axis * (n_axis - 1) / 2.0)
ax.loglog(n_axis, np.abs(first_r - exact_r) / exact_r, label="一阶截断")
ax.loglog(n_axis, np.abs(second_r - exact_r) / exact_r, label="二阶截断")
ax.axvline(1 / eps_r, color="gray", ls=":", lw=1)
ax.text(1 / eps_r + 3, 3e-2, r"$n\sim1/\epsilon$", fontsize=9)
ax.set_xlabel("步数 n")
ax.set_ylabel("半径因子的相对误差")
ax.set_title(r"长期项：$\epsilon=0.1$ 时逼近在 $n\sim1/\epsilon$ 失效")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_05_06_difference_perturbation.png", dpi=150, bbox_inches="tight")
print("\n图片已保存：fig_05_06_difference_perturbation.png")
