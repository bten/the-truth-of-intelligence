# -*- coding: utf-8 -*-
"""
ch12_fourier_density.py
用傅里叶级数拟合一维概率密度函数（Fourier Basis Density Model）的数值核验。

核验四件事：
1) 真值密度在 [-1,1] 上的傅里叶系数 c_n 与特征函数的关系 c_n = phi(-pi*n)/2；
2) 截断级数的 L1 / L2 / Linf 误差随阶数 N 的（谱）下降；
3) 非负性：Dirichlet 截断可能为负，Fejer 平均恒非负；
4) 自相关构造 f = |sum_k a_k e^{i*pi*k*x}|^2 恒非负，且积分 = 2*sum|a_k|^2。

依赖：numpy, matplotlib
运行：python ch12_fourier_density.py
"""

import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
rng = np.random.default_rng(20240307)

HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 1. 真值密度：圆周 [-1,1)（周期 2）上的缠绕高斯混合
# ----------------------------------------------------------------------
MU = np.array([-0.45, 0.18, 0.58])
SD = np.array([0.130, 0.260, 0.085])
WW = np.array([0.35, 0.40, 0.25])


def wrapped_pdf(x, k_terms=8):
    """周期为 2 的缠绕高斯混合密度，定义域 [-1,1]。"""
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    m = np.arange(-k_terms, k_terms + 1)
    for wi, mi, si in zip(WW, MU, SD):
        d = x[..., None] - mi + 2.0 * m
        out += wi * np.sum(np.exp(-0.5 * (d / si) ** 2), axis=-1) / (np.sqrt(2 * np.pi) * si)
    return out


def exact_coeffs(n_max):
    """解析傅里叶系数 c_n = 1/2 * sum_i w_i * exp(-i*pi*n*mu_i - (pi*n*sd_i)^2/2)."""
    n = np.arange(-n_max, n_max + 1)
    c = np.zeros(n.shape, dtype=complex)
    for wi, mi, si in zip(WW, MU, SD):
        c += wi * np.exp(-1j * np.pi * n * mi) * np.exp(-0.5 * (np.pi * n * si) ** 2)
    return n, 0.5 * c


def series(x, n, c):
    """f(x) = sum_n c_n e^{i*pi*n*x}（取实部）。"""
    return np.real(np.exp(1j * np.pi * np.outer(np.asarray(x, float), n)) @ c)


def fejer_series(x, n, c):
    """Fejer 平均：系数乘 (1-|n|/(N+1))，相当于与恒非负的 Fejer 核卷积。"""
    wgt = 1.0 - np.abs(n) / (np.max(np.abs(n)) + 1.0)
    return series(x, n, c * wgt)


xg = np.linspace(-1.0, 1.0, 4097)
p_true = wrapped_pdf(xg)

n0, c0 = exact_coeffs(0)
print("=== 归一化自检（理论：c_0 = 1/2，积分 2c_0 = 1）===")
print(f"解析 c_0 = {c0[0].real:.12f}；数值积分 ∫p dx = {trapz(p_true, xg):.12f}")
print(f"真值密度最小值 min p(x) = {p_true.min():.6e}\n")

# ----------------------------------------------------------------------
# 2. 系数 c_n 与特征函数 phi(t) 的对应：c_n = phi(-pi n)/2
# ----------------------------------------------------------------------
xcf = np.linspace(-1.0, 1.0, 2 ** 15 + 1)
pcf = wrapped_pdf(xcf)
n_ref, c_ref = exact_coeffs(8)
idx = lambda k: k + 8

print("=== 傅里叶系数 vs 特征函数：c_n ?= phi(-pi*n)/2 ===")
print(f"{'n':>3} {'Re c_n':>14} {'Im c_n':>14} {'Re phi/2':>14} {'|err|':>10}")
max_err = 0.0
for k in [0, 1, 2, 3, 5, 8]:
    phi = trapz(pcf * np.exp(-1j * np.pi * k * xcf), xcf)
    err = abs(0.5 * phi - c_ref[idx(k)])
    max_err = max(max_err, err)
    print(f"{k:>3} {c_ref[idx(k)].real:>14.9f} {c_ref[idx(k)].imag:>14.9f}"
          f" {(0.5*phi).real:>14.9f} {err:>10.2e}")
print(f"最大偏差 = {max_err:.2e}（梯形法对周期光滑函数谱精度收敛）\n")

# ----------------------------------------------------------------------
# 3. 截断阶数 N 与 L1 / L2 / Linf 误差
# ----------------------------------------------------------------------
orders = [1, 2, 4, 8, 16, 24, 32]
l1s, l2s, linf = [], [], []
print("=== 截断傅里叶级数的逼近误差（真值已知）===")
print(f"{'N':>3} {'L1':>12} {'L2':>12} {'Linf':>12}")
for N in orders:
    n, c = exact_coeffs(N)
    f = series(xg, n, c)
    e = f - p_true
    l1, l2, li = trapz(np.abs(e), xg), np.sqrt(trapz(e ** 2, xg)), np.abs(e).max()
    l1s.append(l1); l2s.append(l2); linf.append(li)
    print(f"{N:>3} {l1:>12.4e} {l2:>12.4e} {li:>12.4e}")
print()

# ----------------------------------------------------------------------
# 4. 非负性：Dirichlet 截断 vs Fejer 平均
# ----------------------------------------------------------------------
print("=== 非负性：Dirichlet 截断可能为负，Fejer 平均恒非负 ===")
print(f"{'N':>3} {'min Dirichlet':>16} {'min Fejer':>16} {'min eig(Toeplitz)':>20}")
neg_orders = [4, 8, 12, 16, 20, 24]
dir_mins, fej_mins = [], []
for N in neg_orders:
    n, c = exact_coeffs(N)
    dmin = series(xg, n, c).min()
    fmin = fejer_series(xg, n, c).min()
    dir_mins.append(dmin); fej_mins.append(fmin)
    _, c2 = exact_coeffs(2 * N)
    T = c2[np.subtract.outer(n, n) + 2 * N]  # T_ij = c_{n_i - n_j}，Toeplitz
    mineig = np.linalg.eigvalsh(T).min()
    print(f"{N:>3} {dmin:>16.4e} {fmin:>16.4e} {mineig:>20.4e}")
print()

# ----------------------------------------------------------------------
# 5. 自相关构造：p = |sum a_k e^{i*pi*k*x}|^2 / (2*sum|a_k|^2)
# ----------------------------------------------------------------------
print("=== 自相关构造 f = |A(x)|^2 的普适非负性与归一化 ===")
worst_min, worst_rel = np.inf, 0.0
for trial in range(50):
    N = 12
    a = (rng.normal(size=N + 1) + 1j * rng.normal(size=N + 1)) * np.exp(-0.15 * np.arange(N + 1))
    A = np.exp(1j * np.pi * np.outer(xg, np.arange(N + 1))) @ a
    f = np.abs(A) ** 2
    p = f / (2 * np.sum(np.abs(a) ** 2))
    worst_min = min(worst_min, p.min())
    worst_rel = max(worst_rel, abs(trapz(f, xg) - 2 * np.sum(np.abs(a) ** 2)) / (2 * np.sum(np.abs(a) ** 2)))
print(f"50 组随机复数 a 上，归一化密度最小取值 = {worst_min:.6e}（理论 >= 0）")
print(f"Parseval 恒等式 ∫|A|^2 dx = 2*sum|a_k|^2 的最大相对误差 = {worst_rel:.2e}")

N = 12
a = (rng.normal(size=N + 1) + 1j * rng.normal(size=N + 1)) * np.exp(-0.15 * np.arange(N + 1))
A = np.exp(1j * np.pi * np.outer(xg, np.arange(N + 1))) @ a
p_auto = np.abs(A) ** 2 / (2 * np.sum(np.abs(a) ** 2))
print(f"单次构造：∫p dx = {trapz(p_auto, xg):.12f}，min p = {p_auto.min():.3e}\n")

# ----------------------------------------------------------------------
# 6. 只用样本：经验特征函数 + Fejer 加窗
# ----------------------------------------------------------------------
n_samp = 40000
x_fine = np.linspace(-1.0, 1.0, 40001)
pdf_fine = wrapped_pdf(x_fine)
cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf_fine[1:] + pdf_fine[:-1]) * np.diff(x_fine))])
cdf /= cdf[-1]
samples = np.interp(rng.random(n_samp), cdf, x_fine)

Nfit = 24
nn = np.arange(-Nfit, Nfit + 1)
phi_hat = np.mean(np.exp(-1j * np.pi * nn[:, None] * samples[None, :]), axis=1)
c_emp = 0.5 * phi_hat
c_emp[Nfit] = 0.5 + 0j  # 索引 Nfit 对应 n=0；经验特征函数在 0 处恒为 1，保证精确归一

_, c_ex = exact_coeffs(Nfit)
coef_err = np.abs(c_emp - c_ex)[np.abs(nn) <= 8].max()

raw = series(xg, nn, c_emp)
fej = fejer_series(xg, nn, c_emp)
err_raw = trapz(np.abs(raw - p_true), xg)
err_fej = trapz(np.abs(fej - p_true), xg)

# 经验系数的 Toeplitz 矩阵是否半正定？（非负性的线性代数判据）
kid = np.arange(Nfit + 1)
T_emp = c_emp[Nfit + np.abs(np.subtract.outer(kid, kid))]
T_fej = (c_emp * (1.0 - np.abs(nn) / (Nfit + 1.0)))[Nfit + np.abs(np.subtract.outer(kid, kid))]
eig_emp = np.linalg.eigvalsh(T_emp).min()
eig_fej = np.linalg.eigvalsh(T_fej).min()

print(f"=== 仅用 {n_samp} 个样本估计（阶数 N = {Nfit}）===")
print(f"|n|<=8 上经验系数与解析系数的最大偏差 = {coef_err:.4e}（理论量级 n^-1/2 = {n_samp**-0.5:.2e}）")
print(f"原始截断：min f = {raw.min():.4e}，L1 误差 = {err_raw:.4e}，min eig(Toeplitz) = {eig_emp:.4e}")
print(f"Fejer 加窗：min f = {fej.min():.4e}，L1 误差 = {err_fej:.4e}，min eig(Toeplitz) = {eig_fej:.4e}\n")

# ----------------------------------------------------------------------
# 7. 作图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

ax = axes[0]
ax.hist(samples, bins=90, density=True, color="0.80", edgecolor="none", label="samples (n=40000)")
ax.plot(xg, p_true, "k", lw=2.6, label="true density")
for N, col in zip([2, 4, 8, 16], ["tab:blue", "tab:orange", "tab:green", "tab:red"]):
    n, c = exact_coeffs(N)
    ax.plot(xg, series(xg, n, c), col, lw=1.4, alpha=0.9, label=f"Fourier N={N}")
ax.set_xlim(-0.9, 0.85)
ax.set_ylim(0, 2.1)
ax.set_xlabel("x")
ax.set_ylabel("density")
ax.set_title("Truncated Fourier series fit")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.semilogy(orders, l1s, "o-", label=r"$L_1$")
ax.semilogy(orders, l2s, "s-", label=r"$L_2$")
ax.semilogy(orders, linf, "^-", label=r"$L_\infty$")
ax.set_xlabel("truncation order N")
ax.set_ylabel("error")
ax.set_title("Spectral decay of approximation error")
ax.legend()
ax.grid(alpha=0.3, which="both")

ax = axes[2]
ax.plot(neg_orders, dir_mins, "o-", color="tab:red", label="Dirichlet partial sum")
ax.plot(neg_orders, fej_mins, "s-", color="tab:green", label="Fejer mean")
ax.axhline(0.0, color="k", lw=1.0, ls="--")
ax.set_ylim(-0.35, 0.25)
ax.set_xlabel("truncation order N")
ax.set_ylabel(r"$\min_x f_N(x)$")
ax.set_title("Non-negativity: truncation vs Fejer")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
out_png = os.path.join(HERE, "fig_01_12_fourier_density.png")
plt.savefig(out_png, dpi=150, bbox_inches="tight")
print(f"图片已保存: {out_png}")
