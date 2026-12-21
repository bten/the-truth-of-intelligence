# -*- coding: utf-8 -*-
"""
为什么 DeltaNet 要加 L2 Normalize？
  - 递归 S_t = S_{t-1}(I - eta_t k_t k_t^T) + eta_t v_t k_t^T，
    转移矩阵 I - eta k k^T 的特征值为 {1 - eta||k||^2, 1, ..., 1}；
    长期连乘要求所有特征值落在 [-1, 1]，即 0 <= eta||k||^2 <= 2。
  - L2 Normalize + Sigmoid 把范围收紧到 (0,1]。
  - 连续视角（EFLA）：把递归视作 dS/dt = S A + B 在 [t-eta, t] 上的欧拉离散，
    精确解为
        S_t = S_{t-1}(I - (1-e^{-eta||k||^2})/||k||^2 k k^T)
              + (1-e^{-eta||k||^2})/||k||^2 v k^T
  - 验证：不稳定区间导致状态范数爆炸；EFLA 单步误差随 eta||k||^2 增大。

参考：苏剑林《为什么DeltaNet要加L2 Normalize？》
      https://spaces.ac.cn/archives/11486

运行：python ch05_deltanet_l2norm.py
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

D = 8
RNG = np.random.default_rng(0)


def delta_step(S, k, v, eta):
    return S - eta * np.outer(S @ k - v, k)


def efla_step(S, k, v, eta):
    n2 = k @ k
    if n2 < 1e-12:
        return S + eta * np.outer(v, k)
    c = (1 - np.exp(-eta * n2)) / n2
    return S - c * np.outer(S @ k - v, k)


def eigen_check():
    ks = np.linspace(0, 3, 200)
    lam = 1 - ks
    return ks, lam


def simulate(scale, eta=0.5, steps=300):
    S = np.zeros((D, D))
    norms_discrete, norms_efla = [], []
    S2 = np.zeros((D, D))
    for _ in range(steps):
        k = RNG.normal(size=D)
        k *= scale / np.linalg.norm(k)
        v = RNG.normal(size=D)
        S = delta_step(S, k, v, eta)
        S2 = efla_step(S2, k, v, eta)
        norms_discrete.append(np.linalg.norm(S))
        norms_efla.append(np.linalg.norm(S2))
    return np.array(norms_discrete), np.array(norms_efla)


def one_step_error(etas):
    errs = []
    for eta in etas:
        k = RNG.normal(size=D)
        k /= np.linalg.norm(k)
        v = RNG.normal(size=D)
        S = RNG.normal(size=(D, D))
        Sd = delta_step(S, k, v, eta)
        Se = efla_step(S, k, v, eta)
        errs.append(np.linalg.norm(Sd - Se) / (np.linalg.norm(Se) + 1e-12))
    return np.array(errs)


def main():
    ks, lam = eigen_check()

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0))

    ax = axes[0]
    ax.plot(ks, lam, 'b-', label=r'$1-\eta\|k\|^2$')
    ax.axhline(1.0, color='gray', ls=':')
    ax.axhline(-1.0, color='gray', ls=':')
    ax.axvspan(0, 2, color='tab:green', alpha=0.12, label='稳定区间 [0,2]')
    ax.set_xlabel(r'$\eta\|k\|^2$')
    ax.set_ylabel('转移矩阵特征值')
    ax.set_title('L2 Normalize 把特征值锁进 [-1,1]')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    nd, ne = simulate(scale=1.0, eta=0.5)
    nd_bad, _ = simulate(scale=2.2, eta=0.5)

    ax = axes[1]
    ax.semilogy(nd, label=r'$\|k\|=1,\ \eta=0.5$')
    ax.semilogy(nd_bad, label=r'$\|k\|=2.2,\ \eta=0.5$（越界）')
    ax.set_xlabel('步数')
    ax.set_ylabel(r'$\|S_t\|_F$')
    ax.set_title('归一化抑制状态范数爆炸')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    etas = np.array([0.05, 0.1, 0.25, 0.5, 1.0, 2.0])
    errs = one_step_error(etas)
    ax = axes[2]
    ax.semilogx(etas, errs, 'o-')
    ax.set_xlabel(r'步长 $\eta$（$\|k\|=1$）')
    ax.set_ylabel('单步相对误差')
    ax.set_title('EFLA 与离散格式的差异随步长增长')
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_07_05_deltanet_l2norm.png', dpi=150)

    # 特征值数值核对
    k = RNG.normal(size=D)
    k /= np.linalg.norm(k)
    eta = 0.7
    M = np.eye(D) - eta * np.outer(k, k)
    eig = np.sort(np.linalg.eigvalsh(M))
    print(f'特征值：{np.round(eig, 4)}（应为 1-eta={1 - eta:.4f} 与 1）')
    print(f'状态范数：归一化 {nd[-1]:.4f}，越界 {nd_bad[-1]:.4e}')
    print('eta\t单步相对误差')
    for e, err in zip(etas, errs):
        print(f'{e}\t{err:.6e}')
    print('已保存 fig_07_05_deltanet_l2norm.png')


if __name__ == '__main__':
    main()
