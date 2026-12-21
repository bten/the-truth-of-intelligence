# -*- coding: utf-8 -*-
"""
浅谈 Transformer 的初始化、参数化与标准化

参考：苏剑林《浅谈Transformer的初始化、参数化与标准化》
      https://spaces.ac.cn/archives/8620

核验的几条代数结论：
  1) 二阶矩（原点矩）而非方差才是"消失/爆炸"的正确标尺。对无激活的全连接层
         E[y_j^2] = sum_i E[x_i^2] E[w_ij^2] = m E[w^2]
     故保持二阶矩不变得 var(w)=1/m（LeCun）；ReLU 砍掉一半得 2/m（He）。
  2) 非线性的"二阶矩损失"可以积分算出来：标准正态输入下
         E[sigmoid(eps)^2] = 0.293379...,   E[phi(eps)^2] = 0.3557 (Swish)
     所以"输出除以 sqrt(0.293379)"就是微调后的激活函数（SELU 是同一思路）。
  3) NTK 参数化把 1/m 从初始化搬到结构上（除以 sqrt(m)），于是所有参数都可 O(1) 初始化。
  4) Attention 的 E[(q·k)^2] = d，故除以 sqrt(d) 才能让 softmax 前数值方差回到 1。
  5) Post Norm 在初始化阶段等价于每层除以 sqrt(1+sigma^2)，初始 x 与 F(x) 方差均为 1 时
     就是 2^{-1/2}，展开后第 i 块对输出的放大系数为 2^{-(l-i)/2}：
         x_l = x_0/2^{l/2} + F_0(x_0)/2^{l/2} + F_1(x_1)/2^{(l-1)/2} + ...

运行：python ch06_transformer_init_norm.py
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

SIGMOID2 = 0.2933790
SWISH2 = 0.3557


def hermite_nodes(n=220):
    """高斯-埃尔米特节点，用于精确计算 E[f(eps)]，eps ~ N(0,1)。"""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w / np.sqrt(2 * np.pi)


def expectation(f, n=220):
    x, w = hermite_nodes(n)
    return float(np.sum(w * f(x)))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    # ---- 1. 激活函数后的二阶矩：sigmoid 的 0.2934 ----
    s2 = expectation(lambda x: sigmoid(x) ** 2)
    print(f'[激活二阶矩] E[sigmoid(eps)^2] = {s2:.6f}（原文 0.293379），'
          f'微调因子 1/sqrt(.) = {1/np.sqrt(s2):.6f}')

    # 截断正态（+-2 sigma）的方差因子 gamma：解析式 gamma = [(2Phi(2)-1) - 4phi(2)] / (2Phi(2)-1)
    from math import erf, exp, sqrt, pi
    mass = 2 * 0.5 * (1 + erf(2 / sqrt(2))) - 1        # 截断区间的概率质量
    gamma = (mass - 4 * exp(-2) / sqrt(2 * pi)) / mass
    print(f'[截断正态] 方差因子 gamma = {gamma:.7f}（原文 0.7737413），'
          f'标准差需乘 1/sqrt(gamma) = {1/np.sqrt(gamma):.7f}')

    # ---- 2. LeCun / He 初始化：二阶矩在层间是否守恒 ----
    rng = np.random.default_rng(0)
    m_in, n_out, B = 512, 256, 20000
    X = rng.normal(size=(B, m_in))                       # 输入二阶矩为 1
    W_lecun = rng.normal(0, np.sqrt(1 / m_in), size=(m_in, n_out))
    W_xavier = rng.normal(0, np.sqrt(2 / (m_in + n_out)), size=(m_in, n_out))
    Y_plain = X @ W_lecun
    Y_relu = np.maximum(X @ (np.sqrt(2) * W_lecun), 0)     # He：方差 2/m + ReLU
    print(f'[二阶矩守恒] LeCun: E[y^2] = {np.mean(Y_plain**2):.4f}；'
          f'He+ReLU: E[y^2] = {np.mean(Y_relu**2):.4f}（目标 1）；'
          f'Xavier(非方阵)偏差 {abs(np.mean((X@W_xavier)**2)-1):.4f}')

    # ---- 3. Attention 内积的二阶矩 = d ----
    d = 64
    q = rng.normal(size=(400000, d))
    k = rng.normal(size=(400000, d))
    qk = np.sum(q * k, axis=1)
    print(f'[内积] d=64 时 E[(q·k)^2] = {np.mean(qk**2):.2f}（理论 d=64），'
          f'E[(q·k/sqrt(d))^2] = {np.mean((qk/np.sqrt(d))**2):.3f}')

    # ---- 4. Post Norm 的恒等路径权重：第 i 块放大 2^{-(l-i)/2} ----
    l = 12
    dd = 32
    x0 = rng.normal(size=dd)
    amps = []
    for i in range(l):
        F = [np.zeros((dd, dd)) for _ in range(l)]
        F[i] = rng.normal(0, 1 / np.sqrt(dd), size=(dd, dd))   # 输出二阶矩 ~ 1
        # 只保留第 i 块，其余块置零：x_l = 2^{-l/2} x0 + 2^{-(l-i)/2} F_i x_i
        x = x0.copy()
        for t in range(l):
            x = (x + F[t] @ x) / np.sqrt(2.0)
        delta = x - x0 / 2 ** (l / 2)
        ref = F[i] @ (x0 / 2 ** (i / 2))                        # F_i 作用在 x_i 上
        amps.append(np.linalg.norm(delta) / np.linalg.norm(ref))
    amps = np.array(amps)
    pred = np.array([2 ** (-(l - i) / 2) for i in range(l)])
    print(f'[Post Norm] 恒等路径权重 2^(-l/2) = {2**(-l/2):.6f}；'
          f'第 0 块放大系数 {amps[0]:.5f}（理论 {pred[0]:.5f}），'
          f'第 11 块 {amps[-1]:.5f}（理论 {pred[-1]:.5f}）')
    print(f'             放大系数与 2^(-(l-i)/2) 的最大相对误差 '
          f'{np.max(np.abs(amps - pred) / pred):.2e}')

    # ---- 画图 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    ax = axes[0]
    ax.semilogy(np.arange(l), pred, 'o-', color='crimson', label=r'Post Norm: $2^{-(l-i)/2}$')
    ax.semilogy(np.arange(l), np.ones(l), 's--', color='steelblue', label='Pre Norm: 恒为 1')
    ax.semilogy(np.arange(l), amps, 'x', color='black', ms=6, label='数值实测')
    ax.set_xlabel('残差块序号 i（共 12 块）')
    ax.set_ylabel('该块对最终输出的放大系数')
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1])
    ax.set_yticklabels(['1e-3', '1e-2', '1e-1', '1'])
    ax.set_title('Post Norm 削弱恒等通路，Pre Norm 各支路平权')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    ax = axes[1]
    ax.hist(qk, bins=120, density=True, alpha=0.6, color='steelblue', label=r'$q\cdot k$（方差 64）')
    ax.hist(qk / np.sqrt(d), bins=120, density=True, alpha=0.6, color='darkorange',
            label=r'$q\cdot k/\sqrt{d}$（方差 1）')
    ax.axvline(-3, color='k', ls=':', lw=1)
    ax.axvline(3, color='k', ls=':', lw=1, label=r'$\pm 3$')
    ax.set_xlabel('取值')
    ax.set_ylabel('密度')
    ax.set_title(r'$E[(q\cdot k)^2]=d$：除以 $\sqrt{d}$ 才能回到 $O(1)$')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_06_transformer_init_norm.png', dpi=150, bbox_inches='tight')
    print('已保存 fig_05_06_transformer_init_norm.png')


if __name__ == '__main__':
    main()
