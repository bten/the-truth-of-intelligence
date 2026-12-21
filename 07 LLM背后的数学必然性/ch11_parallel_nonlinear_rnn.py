# -*- coding: utf-8 -*-
"""
非线性 RNN 也能并行：把 tanh 递推拆成一系列线性递推的不动点迭代
参考：苏剑林《脑洞大开：非线性RNN居然也可以并行计算？》
      https://spaces.ac.cn/archives/9783

四个数值事实：
  1) x_t = tanh(A x_{t-1} + u_t) 只能串行，但可改写为线性递推的不动点迭代；
  2) 每一步迭代都是 x_t = A x_{t-1} + b_t，可用仿射扫描并行求解；
  3) 基本迭代线性收敛，残差按 ||A|| 的幂次下降；
  4) 谱半径决定收敛速度：rho=0.3 时 8 步到 1e-10，rho=0.9 时 8 步只有 1e-5。

运行：python ch11_parallel_nonlinear_rnn.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['mathtext.fontset'] = 'dejavusans'
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)


def affine_scan(A, b):
    """并行前缀扫描：解 x_t = A x_{t-1} + b_t，x_{-1} = 0"""
    T, d = b.shape
    M = np.tile(A, (T, 1, 1))
    c = b.copy()
    step = 1
    while step < T:
        M2, c2 = M.copy(), c.copy()
        M2[step:] = M[step:] @ M[:-step]
        c2[step:] = np.einsum("tij,tj->ti", M[step:], c[:-step]) + c[step:]
        M, c = M2, c2
        step *= 2
    return c


def nonlinear_rnn_serial(A, u):
    T = len(u)
    x = np.zeros_like(u)
    prev = np.zeros(u.shape[1])
    for t in range(T):
        prev = np.tanh(A @ prev + u[t])
        x[t] = prev
    return x


def fixed_point(A, u, steps=12):
    """x^(n)_t - A x^(n)_t-1 = tanh(A x^(n-1)_t-1 + u_t) - A x^(n-1)_t-1"""
    T = len(u)
    x = np.zeros_like(u)
    hist = []
    for _ in range(steps):
        prev = np.vstack([np.zeros((1, u.shape[1])), x])[:-1]     # x_{t-1}
        arg = prev @ A.T + u
        b = np.tanh(arg) - prev @ A.T
        x = affine_scan(A, b)
        hist.append(x.copy())
    return hist


def newton(A, u, steps=4):
    """sech^2 局部线性化：A_t = sech^2(A x_{t-1} + u_t) ∘ A"""
    x, hist = np.zeros_like(u), []
    for _ in range(steps):
        prev = np.vstack([np.zeros((1, u.shape[1])), x])[:-1]
        arg = prev @ A.T + u
        At = 1 - np.tanh(arg) ** 2
        newx, xp = np.zeros_like(u), np.zeros(u.shape[1])
        for t in range(len(u)):
            xp = (xp * At[t]) @ A.T + np.tanh(arg[t]) - (prev[t] * At[t]) @ A.T
            newx[t] = xp
        x = newx
        hist.append(x.copy())
    return hist


T, d = 48, 8
A = rng.standard_normal((d, d)) * 0.55 / np.sqrt(d)
u = 0.5 * rng.standard_normal((T, d))
x_ref = nonlinear_rnn_serial(A, u)
print("=== 设定：T = %d, d = %d, ||A||_2 = %.4f ===" % (T, d, np.linalg.norm(A, 2)))

# 1. 仿射扫描的正确性（线性递推）
b = rng.standard_normal((T, d))
x_serial = np.zeros_like(b)
prev = np.zeros(d)
for t in range(T):
    prev = A @ prev + b[t]
    x_serial[t] = prev
print("\n=== 仿射扫描 vs 串行线性递推：最大绝对偏差 = %.3e ==="
      % np.abs(affine_scan(A, b) - x_serial).max())

# 2. 不动点迭代的收敛
hist = fixed_point(A, u, 12)
print("\n=== 基本迭代的残差（相对串行结果）===")
for n in (1, 2, 3, 5, 8, 12):
    print("n = %2d: max|x - x*| = %.3e" % (n, np.abs(hist[n - 1] - x_ref).max()))

hist_n = newton(A, u, 4)
print("\n=== sech^2 局部线性化（逐步取 A_t = sech^2·A）===")
for n in (1, 2, 3, 4):
    print("n = %d: max|x - x*| = %.3e" % (n, np.abs(hist_n[n - 1] - x_ref).max()))

# 3. 谱半径对收敛速度的影响
print("\n=== 谱半径与 8 步后的残差 ===")
for rho in (0.3, 0.5, 0.7, 0.9):
    Ar = A / max(np.linalg.norm(A, 2), 1e-12) * rho
    xr = nonlinear_rnn_serial(Ar, u)
    h = fixed_point(Ar, u, 8)
    print("rho = %.1f: 1 步残差 = %.3e, 8 步残差 = %.3e"
          % (rho, np.abs(h[0] - xr).max(), np.abs(h[7] - xr).max()))

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
res = [np.abs(h - x_ref).max() for h in hist]
axes[0].semilogy(np.arange(1, 13), res, "o-", label="基本不动点迭代")
axes[0].semilogy(np.arange(1, 5), [np.abs(h - x_ref).max() for h in hist_n], "s--",
                 label="sech^2 局部线性化")
for rho in (0.3, 0.5, 0.7, 0.9):
    Ar = A / max(np.linalg.norm(A, 2), 1e-12) * rho
    xr = nonlinear_rnn_serial(Ar, u)
    h = fixed_point(Ar, u, 20)
    axes[1].semilogy(np.arange(1, 21), [np.abs(hh - xr).max() for hh in h], "o-", ms=3,
                     label="rho = %.1f" % rho)

from matplotlib.ticker import FuncFormatter, NullFormatter
pairs = [("迭代步数 n", "与串行递推的最大偏差", "两种迭代的收敛速度"),
         ("迭代步数 n", "残差", "谱半径越小收敛越快")]
for ax, (xl, yl, t) in zip(axes, pairs):
    ax.set_xlabel(xl), ax.set_ylabel(yl), ax.set_title(t)
    ax.set_ylim(1e-17, 1), ax.grid(alpha=0.3, which="both"), ax.legend()
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%.0e" % v))
    ax.yaxis.set_minor_formatter(NullFormatter())

plt.tight_layout()
plt.savefig("fig_07_11_parallel_nonlinear_rnn.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_11_parallel_nonlinear_rnn.png")
