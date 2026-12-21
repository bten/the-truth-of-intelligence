# -*- coding: utf-8 -*-
"""
注意力机制真的可以“集中注意力”吗？
  - 稀疏度指标 S(a)=E|a|/sqrt(E a^2)；
  - 标准 Attention（f=exp）：S = exp(-sigma^2 ||q||^2 / 2)，可任意趋近 0；
  - 线性 Attention（f=identity）：S 有正的下限；
  - 带显式 Decay 的线性 RNN：S 随 n 趋于 0，但只能表达固定衰减。

参考：苏剑林《注意力机制真的可以“集中注意力”吗？》
      https://spaces.ac.cn/archives/9889

运行：python ch07_05_attention_sparsity.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import math

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)


def sparsity(a):
    """S(a) = E|a| / sqrt(E a^2)，对整体缩放不变。"""
    a = np.asarray(a, dtype=float)
    return np.mean(np.abs(a)) / np.sqrt(np.mean(a ** 2))


def main():
    # ---------- 1. softmax：S = exp(-d^2/2)，d = sigma ||q|| ----------
    eps = rng.normal(size=2_000_000)
    d_grid = np.linspace(0.0, 3.0, 25)
    S_exp_mc = []
    for d in d_grid:
        a = np.exp(d * eps)                 # 等价于 q·k = sigma||q|| * eps
        S_exp_mc.append(sparsity(a))
    S_exp_mc = np.array(S_exp_mc)
    S_exp_th = np.exp(-d_grid ** 2 / 2)

    # ---------- 2. 极简线性 f=identity：a = beta + gamma*eps ----------
    beta_grid = np.linspace(-3, 3, 61)
    gamma = 1.0
    S_id_mc, S_id_th = [], []
    for b in beta_grid:
        a = b + gamma * eps
        S_id_mc.append(sparsity(a))
        # E|X| = beta*erf(beta/(sqrt2 gamma)) + gamma*sqrt(2/pi)*exp(-beta^2/(2gamma^2))
        Eabs = b * math.erf(b / (np.sqrt(2) * gamma))
        Eabs += gamma * np.sqrt(2 / np.pi) * np.exp(-b ** 2 / (2 * gamma ** 2))
        S_id_th.append(Eabs / np.sqrt(b ** 2 + gamma ** 2))
    S_id_th = np.array(S_id_th)

    # ---------- 3. relu^2 的 GAU：只有 beta<0 才有机会稀疏 ----------
    S_relu2 = []
    for b in beta_grid:
        a = np.maximum(b + gamma * eps, 0.0) ** 2
        S_relu2.append(sparsity(a))

    # ---------- 4. 非负线性 Attention：S = 1/sqrt(1+q^T Sigma q/(q^T mu)^2) ----------
    dim = 64
    mu_val, sigma_val = 1.0, 1.0
    q = rng.random(dim) + 0.1
    kseq = mu_val + sigma_val * rng.normal(size=(200000, dim))
    a = kseq @ q
    S_lin = sparsity(a)
    ratio = sigma_val / mu_val * np.linalg.norm(q, 2) / np.linalg.norm(q, 1)
    S_lin_th = 1 / np.sqrt(1 + ratio ** 2)

    # ---------- 5. 线性衰减 a=(lambda^{n-1},...,1) ----------
    lam = 0.9
    ns = np.arange(1, 200)
    S_decay_th, S_decay_mc = [], []
    for n in ns:
        a = lam ** np.arange(n - 1, -1, -1)
        S_decay_mc.append(sparsity(a))
        # 精确式：sqrt( (1-lam^n)(1+lam) / (n(1-lam)(1+lam^n)) )
        S_decay_th.append(np.sqrt((1 - lam ** n) * (1 + lam) /
                                  (n * (1 - lam) * (1 + lam ** n))))

    print(f'softmax d=2: 实测 {S_exp_mc[np.argmin(abs(d_grid-2))]:.6f}, '
          f'理论 {np.exp(-2):.6f}')
    print(f'identity 最小稀疏度: {min(S_id_mc):.4f}（beta={beta_grid[int(np.argmin(S_id_mc))]:.2f}）')
    print(f'relu2 最小稀疏度: {min(S_relu2):.4f}（beta={beta_grid[int(np.argmin(S_relu2))]:.2f}）')
    print(f'非负线性 Attention：实测 {S_lin:.6f}, 理论 {S_lin_th:.6f}')
    print(f'decay lambda=0.9, n=199: {S_decay_mc[-1]:.6f}')

    # ---------- 绘图 ----------
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    ax = axes[0, 0]
    ax.plot(d_grid, S_exp_mc, 'o', ms=3, label='Monte Carlo')
    ax.plot(d_grid, S_exp_th, 'r--', label=r'$\exp(-d^2/2)$')
    ax.set_xlabel(r'$d=\sigma\|q\|$')
    ax.set_ylabel('稀疏度 S(a)')
    ax.set_title('标准 Attention：可任意稀疏')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(beta_grid, S_id_mc, label='f=identity（数值）')
    ax.plot(beta_grid, S_id_th, 'r--', label='解析式')
    ax.plot(beta_grid, S_relu2, label=r'$f=\mathrm{relu}^2$')
    ax.axhline(0, color='gray', lw=0.8)
    ax.set_xlabel(r'$\beta=q\cdot\mu$')
    ax.set_ylabel('稀疏度 S(a)')
    ax.set_title('线性/GAU：稀疏度存在下限')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(ns, S_decay_mc, label='线性衰减（数值）')
    ax.plot(ns, S_decay_th, 'r--', label='解析式')
    ax.set_xlabel('序列长度 n')
    ax.set_ylabel('稀疏度 S(a)')
    ax.set_title(r'Decay RNN（$\lambda=0.9$）：S 随 n 趋于 0')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    labels = ['softmax\n(d=2)', 'identity\n(min)', 'relu2\n(min)', 'decay\n(n=199)']
    vals = [np.exp(-2), min(S_id_mc), min(S_relu2), S_decay_mc[-1]]
    bars = ax.bar(labels, vals, color=['tab:blue', 'tab:orange', 'tab:green', 'tab:red'])
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 0.01, f'{v:.3f}',
                ha='center', fontsize=9)
    ax.set_ylabel('稀疏度 S(a)')
    ax.set_title('谁能真正“集中注意力”：稀疏度下限对比')
    ax.grid(alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('fig_07_05_attention_sparsity.png', dpi=150)
    print('已保存 fig_07_05_attention_sparsity.png')


if __name__ == '__main__':
    main()
