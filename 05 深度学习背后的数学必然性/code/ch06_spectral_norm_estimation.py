# -*- coding: utf-8 -*-
"""
如何更科学地估计矩阵的谱范数？
  - 幂迭代（Power Iteration）给出下界；
  - Krylov 子空间加速：复用全部迭代向量；
  - Schatten-2k 范数给出严格上界，并在对数域稳定计算。

运行：python ch06_spectral_norm_estimation.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']


def make_matrix(n=120, m=80, seed=0):
    rng = np.random.default_rng(seed)
    # 预设谱：指数衰减，便于观察相邻奇异值比对收敛速度的影响
    s = np.exp(-0.06 * np.arange(m))
    s[0] = 1.0
    U, _ = np.linalg.qr(rng.normal(size=(n, m)))
    V, _ = np.linalg.qr(rng.normal(size=(m, m)))
    return U @ np.diag(s) @ V.T, s


def power_iteration(W, T, v0=None):
    m = W.shape[1]
    v = v0 if v0 is not None else np.random.default_rng(1).normal(size=m)
    v /= np.linalg.norm(v)
    hist = [np.linalg.norm(W @ v)]
    for _ in range(T):
        v = W.T @ (W @ v)
        v /= np.linalg.norm(v)
        hist.append(np.linalg.norm(W @ v))
    return np.array(hist), v


def krylov_estimate(W, T, v0=None):
    """复用 T 步幂迭代历史，在 Krylov 子空间上做 Rayleigh-Ritz。"""
    m = W.shape[1]
    v = v0 if v0 is not None else np.random.default_rng(1).normal(size=m)
    v /= np.linalg.norm(v)
    vs = []
    for _ in range(T):
        vs.append(v)
        v = W.T @ (W @ v)
        v /= np.linalg.norm(v)
    Q, _ = np.linalg.qr(np.column_stack(vs))
    A = W @ Q
    ev = np.linalg.eigvalsh(A.T @ A)
    return np.sqrt(max(ev[-1], 0.0))


def schatten_upper_bound(W, T):
    """稳定计算 ||W||_{S, 2^(T+1)}，作为谱范数的严格上界。"""
    M = W.T @ W
    s = np.trace(M)
    logS = np.log(s)
    M = M / s
    for _ in range(T):
        M = M @ M
        s = np.trace(M)
        logS = 2.0 * logS + np.log(s)
        M = M / s
    logf = 0.5 * np.log(np.sum(M ** 2))
    return np.exp((logS + logf) / 2.0 ** (T + 1))


def main():
    W, s = make_matrix()
    sigma1 = s[0]

    Ts = np.arange(1, 13)
    pi_err, kry_err = [], []
    for T in Ts:
        pi_hist, _ = power_iteration(W, T)
        pi_err.append(abs(pi_hist[-1] - sigma1) / sigma1)
        kry_err.append(abs(krylov_estimate(W, T) - sigma1) / sigma1)

    lower = np.array([power_iteration(W, T)[0][-1] for T in Ts])
    upper = np.array([schatten_upper_bound(W, T) for T in Ts])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    ax = axes[0]
    ax.semilogy(Ts, pi_err, 'o-', label='朴素幂迭代')
    ax.semilogy(Ts, kry_err, 's--', label='Krylov 子空间加速')
    ax.set_xlabel('幂迭代步数 T')
    ax.set_ylabel('相对误差 |估计-真实|/真实')
    ax.set_title('Krylov 复用迭代历史显著加速')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.semilogy(Ts, upper - sigma1, 'r-^', label='Schatten 上界 - 真实值')
    ax.semilogy(Ts, sigma1 - lower, 'b-v', label='真实值 - 幂迭代下界')
    ax.axhline(1e-12, color='gray', ls=':', lw=1)
    ax.set_xlabel('阶数参数 T')
    ax.set_ylabel('误差间隙')
    ax.set_title('下界与严格上界从两侧夹逼谱范数')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_06_spectral_norm_est.png', dpi=150)

    T = 8
    print(f'真实谱范数: {sigma1:.6f}')
    print(f'幂迭代 T={T}: {power_iteration(W, T)[0][-1]:.6f}')
    print(f'Krylov  T={T}: {krylov_estimate(W, T):.6f}')
    print(f'Schatten上界 T={T}: {schatten_upper_bound(W, T):.6f}')
    print('已保存 fig_05_06_spectral_norm_est.png')


if __name__ == '__main__':
    main()
