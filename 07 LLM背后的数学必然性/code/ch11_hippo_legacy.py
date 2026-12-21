# -*- coding: utf-8 -*-
"""
HiPPO 的遗留问题：离散格式、尺度等变、长尾衰减、O(d) 计算

LegT 的 ODE 在分段常数输入下有精确解
    x_{k+1} = e^{εA} x_k + A^{-1}(e^{εA}-I) B u_k
前向 Euler / 双线性格式分别只有 O(ε) / O(ε²) 精度，且前向 Euler 有
稳定性上限 ε* = 2/|λ_max|。LegS 满足时间尺度等变，记忆按多项式衰减，
A 与向量的乘法以及 (I-λA)^{-1} 都能在 O(d) 内完成。

运行：python ch11_hippo_legacy.py
"""

import time
import numpy as np
from scipy.linalg import expm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def hippo_legt(d, w=1.0):
    idx = np.arange(d)
    s = np.sqrt(np.outer(2 * idx + 1, 2 * idx + 1))
    A = np.empty((d, d))
    for i in range(d):
        for k in range(d):
            sign = 1.0 if k < i else (-1.0) ** (i - k)
            A[i, k] = -sign * s[i, k] / w
    B = np.sqrt(2.0 * (2 * idx + 1.0)) / w
    return A, B


def hippo_legs(d):
    idx = np.arange(d)
    s = np.sqrt(np.outer(2 * idx + 1, 2 * idx + 1))
    A = -np.tril(s, -1)
    A[np.diag_indices(d)] = -(idx + 1.0)
    B = np.sqrt(2.0 * (2 * idx + 1.0))
    return A, B


def run_legt(u, d, eps, scheme, T=1.0):
    A, B = hippo_legt(d, 1.0)
    K = int(round(T / eps))
    x = np.zeros(d)
    E = expm(eps * A)
    Minv = np.linalg.inv(np.eye(d) - 0.5 * eps * A)
    for k in range(K):
        uk = u(k * eps)
        if scheme == 'exact':
            x = E @ x + np.linalg.solve(A, (E - np.eye(d)) @ B) * uk
        elif scheme == 'euler':
            x = (np.eye(d) + eps * A) @ x + eps * B * uk
        else:  # bilinear
            x = Minv @ ((np.eye(d) + 0.5 * eps * A) @ x + eps * B * uk)
    return x


def integrate_legs(u, T0, T1, d, steps=6000):
    A, B = hippo_legs(d)
    xg, wg = np.polynomial.legendre.leggauss(200)
    x = np.array([np.sum(wg * u((xg + 1) * 0.5 * T0) *
                          np.sqrt((2 * n + 1) / 2) *
                          np.polynomial.legendre.legval(
                              xg, np.eye(n + 1)[-1]))
                  for n in range(d)])
    tau, h = np.log(T0), (np.log(T1) - np.log(T0)) / steps

    def f(tau, x):
        return A @ x + B * u(np.exp(tau))

    for _ in range(steps):
        k1 = f(tau, x)
        k2 = f(tau + h / 2, x + h * k1 / 2)
        k3 = f(tau + h / 2, x + h * k2 / 2)
        k4 = f(tau + h, x + h * k3)
        x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        tau += h
    return x


def legs_apply(d, v):
    """HiPPO-LegS 的 A 与向量相乘，O(d)。"""
    n = np.arange(d)
    s = np.sqrt(2 * n + 1.0)
    return n * v - s * np.cumsum(s * v)


def legs_solve(d, lam, v):
    """解 (I - lam*A) z = v，O(d) 的标量递推。"""
    n = np.arange(d)
    s = np.sqrt(2 * n + 1.0)
    S = np.zeros(d)
    prev = 0.0
    for i in range(d):
        S[i] = ((1 - lam * n[i]) * prev + s[i] * v[i]) / (1 + lam * n[i] + lam)
        prev = S[i]
    z = (S - np.concatenate([[0.0], S[:-1]])) / s
    return z


def main():
    np.random.seed(0)
    u = lambda t: np.exp(-t) * np.cos(2 * t) + 1.0
    d = 8

    # 1. 离散格式精度
    eps_list = [0.05, 0.025, 0.0125, 0.00625]
    err_eur, err_bil = [], []
    for eps in eps_list:
        xe = run_legt(u, d, eps, 'exact')
        xf = run_legt(u, d, eps, 'euler')
        xb = run_legt(u, d, eps, 'bilinear')
        err_eur.append(np.linalg.norm(xf - xe) / np.linalg.norm(xe))
        err_bil.append(np.linalg.norm(xb - xe) / np.linalg.norm(xe))
        print(f"eps={eps:7.5f}: Euler 相对误差 {err_eur[-1]:.3e}, "
              f"双线性相对误差 {err_bil[-1]:.3e}")
    e_eur, e_bil = np.array(err_eur), np.array(err_bil)
    print("  相邻两行误差比 —— Euler:", np.round(e_eur[:-1] / e_eur[1:], 2),
          " 双线性:", np.round(e_bil[:-1] / e_bil[1:], 2))

    A, _ = hippo_legt(d, 1.0)
    ev = np.linalg.eigvals(A)
    bound = np.min(2 * np.abs(ev.real) / np.abs(ev) ** 2)
    x_eu = run_legt(u, d, 0.2, 'euler')
    x_ex = run_legt(u, d, 0.2, 'exact')
    x_bi = run_legt(u, d, 0.2, 'bilinear')
    print(f"LegT 的特征值含大虚部（最大 |Im| = {np.abs(ev.imag).max():.1f}），"
          f"前向 Euler 稳定上限 eps* = min 2|Re|/|λ|² = {bound:.4f}")
    print(f"  eps=0.2 远超 eps*：Euler 相对误差 "
          f"{np.linalg.norm(x_eu - x_ex) / np.linalg.norm(x_ex):.1f}，"
          f"而 A-稳定的双线性格式仅 "
          f"{np.linalg.norm(x_bi - x_ex) / np.linalg.norm(x_ex):.2e}")

    # 2. LegS 的多项式衰减：x(n) = (m/n)^A x(m) = expm(A ln(n/m)) x(m)
    d16 = 16
    A16, _ = hippo_legs(d16)
    xm = np.random.randn(d16)
    ns = np.logspace(0, 5, 80)
    ratios = np.array([np.linalg.norm(expm(A16 * np.log(n)) @ xm) /
                       np.linalg.norm(xm) for n in ns])
    tail = ns >= 1e3
    slope = np.polyfit(np.log(ns[tail]), np.log(ratios[tail]), 1)[0]
    i10 = np.argmin(np.abs(ns - 10))
    i14 = np.argmin(np.abs(ns - 1e4))
    print(f"LegS 记忆衰减: 尾段 log-log 斜率 {slope:.3f}（理论 -1）；"
          f"n=10 -> {ratios[i10]:.4f}, n=1e4 -> {ratios[i14]:.2e}；"
          f"n·||x(n)|| 渐近常数 {ns[i14] * ratios[i14]:.2f}")

    # 3. 时间尺度等变
    f = lambda t: np.exp(-0.5 * t) * np.sin(3 * t) + 1.0
    xa = integrate_legs(f, 1e-3, 2.0, 8)
    xb = integrate_legs(lambda t: f(2 * t), 1e-3, 1.0, 8)
    print(f"尺度等变: x(2) 与 u->u(2t) 后 x(1) 的最大相对差 "
          f"{np.abs(xa - xb).max() / np.abs(xa).max():.2e}")

    # 4. O(d) 的乘法与解方程
    dd = 512
    Ad, _ = hippo_legs(dd)
    v = np.random.randn(dd)
    reps = 300
    t0 = time.perf_counter()
    for _ in range(reps):
        Ad @ v
    t1 = time.perf_counter()
    for _ in range(reps):
        legs_apply(dd, v)
    t2 = time.perf_counter()
    fast = legs_apply(dd, v)
    print(f"d={dd} 快速 A v 与稠密乘法的最大误差 "
          f"{np.abs(fast - Ad @ v).max():.2e}；平均耗时比 "
          f"{(t1 - t0) / (t2 - t1):.1f}x（稠密/快速）")
    lam0 = 0.7
    z_dense = np.linalg.solve(np.eye(dd) - lam0 * Ad, v)
    z_fast = legs_solve(dd, lam0, v)
    print(f"(I-{lam0}A)^(-1)v 快速递推与直接求解的最大误差 "
          f"{np.abs(z_fast - z_dense).max():.2e}")

    # 绘图
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    ax = axes[0]
    e = np.array(eps_list)
    ax.loglog(e, err_eur, 'o-', label='forward Euler', color='tab:red')
    ax.loglog(e, err_bil, 's-', label='bilinear', color='tab:blue')
    ax.loglog(e, err_eur[0] * (e / e[0]), 'k:', lw=1, label='O(eps)')
    ax.loglog(e, err_bil[0] * (e / e[0]) ** 2, 'k--', lw=1, label='O(eps^2)')
    ax.invert_xaxis()
    ax.set_xlabel('step size eps')
    ax.set_ylabel('relative error at T=1')
    ax.set_title('LegT discretization (d=8)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.loglog(ns, ratios, '-', color='tab:purple')
    ax.loglog(ns, 1.0 / ns, 'k:', label='~ (m/n)^1')
    ax.set_xlabel('time t (m=1)')
    ax.set_ylabel('||x(t)|| / ||x(m)||')
    ax.set_title(f'Polynomial decay, slope={slope:.3f}')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    ax = axes[2]
    ax.plot(np.arange(8), xa, 'o-', label='x(T) for u(t) on [0,2]')
    ax.plot(np.arange(8), xb, 's--', label='x(T) for u(2t) on [0,1]')
    ax.set_xlabel('coefficient index n')
    ax.set_ylabel('state')
    ax.set_title('Time-scale equivariance')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_07_11_hippo_legacy.png', dpi=150)
    print('已保存 fig_07_11_hippo_legacy.png')


if __name__ == '__main__':
    main()
