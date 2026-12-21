# -*- coding: utf-8 -*-
"""
HiPPO-LegS：最优多项式投影导出的线性系统

用正交基动态逼近实时函数 u(t)，投影系数的动力学恰好是线性 ODE

    x'(t) = A/t · x(t) + B/t · u(t)

LegS 的 A、B 有解析形式
    A[n,k] = -sqrt((2n+1)(2k+1))  (k<n),  -(n+1)  (k=n),  0  (k>n)
    B[n]   = sqrt(2(2n+1))

最后取 B=√2·√(2n+1)，使得状态 x(t) 恰好等于标准正交 Legendre 基下的
投影系数；若再整体除以 √2 就得到 S4 常用的 B_n=√(2n+1)。

本脚本核验：A 的特征值恰为 -1..-d；从 ODE 积分得到的系数与
[0,T] 上 Legendre 最小二乘投影一致；Legendre 系数几何衰减。

运行：python ch11_hippo_matrix.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def hippo_legs(d):
    """HiPPO-LegS 的 A、B（采用 λ_n=√2 的缩放，B_n=√(2n+1)）。"""
    idx = np.arange(d)
    s = np.sqrt(np.outer(2 * idx + 1, 2 * idx + 1))
    A = -np.tril(s, -1)                      # 严格下三角：k<n
    A[np.diag_indices(d)] = -(idx + 1.0)     # 对角：-(n+1)
    B = np.sqrt(2.0 * (2 * idx + 1.0))       # = √2·√(2n+1)
    return A, B


def leg_basis(n, s):
    """第 n 个标准正交 Legendre 基 g_n(s)=sqrt((2n+1)/2)·p_n(s)。"""
    c = np.zeros(n + 1)
    c[-1] = 1.0
    return np.sqrt((2 * n + 1) / 2) * np.polynomial.legendre.legval(s, c)


def leg_project(u, T, d):
    """[0,T] 上 u 到前 d 个标准正交 Legendre 基的最小二乘投影系数。"""
    xg, wg = np.polynomial.legendre.leggauss(200)
    vals = u((xg + 1) * 0.5 * T)
    c = np.empty(d)
    for n in range(d):
        c[n] = np.sum(wg * vals * leg_basis(n, xg))
    return c


def reconstruct(c, t):
    """用系数 c 在 t∈[0,1] 上重构 u(t)。"""
    s = 2 * t - 1
    out = np.zeros_like(t)
    for n, cn in enumerate(c):
        out += cn * leg_basis(n, s)
    return out


def integrate(u, T0, T1, d, steps=3000):
    """在 τ=ln t 下积分 dx/dτ = A x + B u(e^τ)，避免 1/t 奇异。"""
    A, B = hippo_legs(d)
    x = leg_project(u, T0, d)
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


def main():
    u = lambda t: np.exp(0.7 * t) * np.cos(3 * t) + 0.5

    # 1. 特征值
    A8, _ = hippo_legs(8)
    eig = np.sort(np.linalg.eigvals(A8).real)
    print("d=8 时 A 的特征值:", np.round(eig, 6))
    print(f"  与 -d..-1 的最大偏差: {np.abs(eig + np.arange(8, 0, -1)).max():.2e}")

    # 2. ODE 积分结果 vs [0,T] 上的最优投影；以及投影自身的截断误差
    dims = [4, 8, 16, 32, 64]
    errs, trunc = [], []
    tgrid = np.linspace(0, 1, 2000)
    for d in dims:
        x_ode = integrate(u, 1e-3, 1.0, d, steps=8000)
        c_exact = leg_project(u, 1.0, d)
        errs.append(np.linalg.norm(x_ode - c_exact) / np.linalg.norm(c_exact))
        rec = reconstruct(c_exact, tgrid)
        trunc.append(np.linalg.norm(rec - u(tgrid)) / np.linalg.norm(u(tgrid)))
        print(f"d={d:2d}: ODE 与最优投影的相对误差 {errs[-1]:.3e}；"
              f"d 阶投影对 u 的相对截断误差 {trunc[-1]:.3e}")

    # 3. 系数的几何衰减
    c16 = leg_project(u, 1.0, 16)
    mag = np.abs(c16)
    print("d=16 的 |c_n| (n=0..11):", np.array2string(mag[:12], precision=3))
    ratios = mag[1:12] / mag[:11]
    print(f"  相邻系数比 |c_(n+1)|/|c_n|: 最小 {ratios.min():.3f}, "
          f"最大 {ratios.max():.3f}, 末段 {ratios[-3:].round(3)}")

    # 4. 重构
    t = np.linspace(0, 1, 400)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    ax = axes[0]
    ax.plot(eig, np.zeros_like(eig), 'o', color='tab:blue')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlabel('Re(lambda)')
    ax.set_ylabel('Im(lambda)')
    ax.set_title('Eigenvalues of HiPPO-LegS A (d=8)')
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.semilogy(dims, trunc, 's-', color='tab:blue', label='projection truncation error')
    ax.semilogy(dims, errs, 'o--', color='tab:red', label='ODE vs. projection')
    ax.set_xlabel('state size d')
    ax.set_ylabel('relative error')
    ax.set_title('Fidelity at T=1')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(t, u(t), 'k-', lw=2, label='u(t)')
    for d, style in [(4, '--'), (8, '-.'), (16, ':')]:
        ax.plot(t, reconstruct(leg_project(u, 1.0, d), t), style, lw=1.4,
                label=f'degree {d-1} projection')
    ax.set_xlabel('t')
    ax.set_ylabel('u(t)')
    ax.set_title('Legendre reconstruction on [0,1]')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_07_11_hippo_matrix.png', dpi=150)
    print('已保存 fig_07_11_hippo_matrix.png')


if __name__ == '__main__':
    main()
