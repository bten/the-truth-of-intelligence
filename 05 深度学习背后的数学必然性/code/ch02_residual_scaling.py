# -*- coding: utf-8 -*-
"""
第 2 章 2.10 前沿进展：为什么需要残差？——一个来自 DeepNet 的视角

无残差的前馈网络：
    y = φ_l( ... φ_1(x W_1) ... W_l )
前向稳定性（二阶矩不变）要求初始化方差 1/n，此时反向二阶矩被固定为原来的
m/n 倍，与层数 N 无关 —— 因此无法把参数梯度缩放到 O(1/√N)，"增量爆炸"无解。

残差结构：
    y = x + ε f(x; θ)
    ∂y/∂x = I + ε ∂f/∂x
    ∂L/∂θ = ε (∂L/∂y)(∂f/∂θ)
只要 ε 足够小，前向、反向都稳定；同时参数梯度被 ε 线性缩放，
取 ε = 1/√N 即可把增量压回 O(1)。

"足够小"到底多小：
    一维   ：每层膨胀因子 ≈ 1+ε，N 层后 (1+ε)^N
    高维   ：v 与 ε v ∂f/∂x 近似正交，膨胀因子 ≈ 1+ε²
因此一维需要 ε=O(1/N)，高维 ε=1/√N 即可。

输出：fig_05_02_residual_scaling.png
"""

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

N = 1000                       # 总深度
eps = 1.0 / np.sqrt(N)         # 残差缩放系数
t = np.arange(1, N + 1)

# 一维残差：膨胀因子 (1+ε)^t
amp_1d = (1.0 + eps) ** t

# 高维残差：二阶矩膨胀因子 (1+ε²)^{t/2}
amp_highdim = (1.0 + eps ** 2) ** (t / 2.0)

# 一维但取 ε=1/N：此时 (1+1/N)^N -> e
amp_safe = (1.0 + 1.0 / N) ** t

print("=== 残差缩放与传播稳定性（N=1000, ε=1/√N）===")
print(f"一维膨胀因子 (1+1/√N)^N            = {amp_1d[-1]:.3e}  （指数级爆炸）")
print(f"高维膨胀因子 (1+1/N)^(N/2)          = {amp_highdim[-1]:.4f}  （有界，≈√e）")
print(f"一维取 ε=1/N 时 (1+1/N)^N           = {amp_safe[-1]:.4f}  （有界，≈e）")
print(f"参数梯度缩放：无残差 O(1) vs 残差 ε=1/√N = {eps:.5f}")

# ---------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

ax = axes[0]
ax.semilogy(t, amp_1d, color='crimson', lw=2.2,
            label=r'1-D residual, $\varepsilon=1/\sqrt{N}$: $(1+\varepsilon)^t$')
ax.semilogy(t, amp_highdim, color='royalblue', lw=2.2,
            label=r'High-dim residual: $(1+\varepsilon^2)^{t/2}$')
ax.semilogy(t, amp_safe, color='seagreen', lw=2.0, ls='--',
            label=r'1-D residual, $\varepsilon=1/N$: $(1+\varepsilon)^t$')
ax.set_xlabel('Propagation depth  t')
ax.set_ylabel('Amplification factor (log scale)')
ax.set_title('Residual scaling: 1-D vs. high-dimensional')
ax.grid(True, which='both', ls=':', alpha=0.5)
ax.legend(fontsize=8.5)

ax = axes[1]
depth = np.logspace(1, 4, 200)
ax.loglog(depth, np.ones_like(depth), color='crimson', lw=2.2,
          label=r'No residual: parameter gradient $O(1)$')
ax.loglog(depth, depth ** -0.5, color='royalblue', lw=2.2,
          label=r'Residual $\varepsilon=1/\sqrt{N}$: $O(N^{-1/2})$')
ax.set_xlabel('Depth  N')
ax.set_ylabel(r'Parameter gradient scale $\|\partial L/\partial\theta\|$')
ax.set_title('Residual is what makes gradient scaling possible')
ax.grid(True, which='both', ls=':', alpha=0.5)
ax.legend(fontsize=9)

fig.tight_layout()
fig.savefig('fig_05_02_residual_scaling.png', dpi=150, bbox_inches='tight')
print("saved: fig_05_02_residual_scaling.png")
