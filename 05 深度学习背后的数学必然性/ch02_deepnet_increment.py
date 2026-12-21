# -*- coding: utf-8 -*-
"""
第 2 章 2.8 前沿进展：DeepNet —— 增量爆炸与量级缩放

从两步量级分析出发：
  1) 参数扰动 Δθ 引起的损失增量  ΔL ≈ <∇L, Δθ>
     - SGD  : Δθ = -η∇L  =>  ΔL ≈ -η||∇L||²
     - Adam : Δθ = -η sign(∇L) => ΔL ≈ -η||∇L||_1
  2) 设模型有 2N 个参数矩阵（N 层注意力 + N 层 FFN），每个矩阵梯度量级为 g，
     则 ||∇L||² = O(2N g²)，||∇L||_1 = O(2N g)。
     若 g = O(1)（只做常规初始化/Norm），则 ΔL = O(ηN) —— 这就是"增量爆炸"。

要抵消深度 N，需要：
     SGD  : g = O(1/√(2N))      -> α=(2N)^{1/4}, λ=(2N)^{-1/4}
     Adam : g = O(1/(2N))       -> α=(2N)^{1/2}, λ=(2N)^{-1/2}
其中 x_{l+1}=LN(α x_l + F(x_l))，残差分支权重按 λ 缩放（即 λ/α 控制梯度量级）。

脚本输出：
  - fig_05_02_deepnet_increment.png：左图 ΔL/η 随深度变化，右图三种 α/λ 取法下
    "相对步长 Δθ/λ" 随深度变化（说明为何取对称解 α=M^{1/4}, λ=M^{-1/4}）。
"""

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# ---------------------------------------------------------------
# 深度网格：N 表示 Transformer 的层数，参数矩阵总数 M = 2N
# ---------------------------------------------------------------
N = np.logspace(1, 4, 200)          # 10 ~ 10000 层
M = 2.0 * N                          # 注意力 + FFN 的矩阵总数

# 未缩放：每个矩阵梯度 O(1)
dL_naive = M

# DeepNorm 缩放：SGD 取 g = M^{-1/2}，Adam 取 g = M^{-1}
# 两种情形下的 ΔL/η 都恰好被压回 O(1)
dL_sgd = M * (M ** -0.5) ** 2         # ≡ 1
dL_adam = M * (M ** -1.0)             # ≡ 1

# ---------------------------------------------------------------
# 右图：三种 α/λ 取法下的相对步长 Δθ/λ（取学习率 η=1）
#   另解一：α=1,      λ=M^{-1/2}  -> 相对步长 1（初始步幅没变小）
#   另解二：α=M^{1/2}, λ=1        -> 相对步长 M^{-1/2}（学得极慢）
#   对称解：α=M^{1/4}, λ=M^{-1/4} -> 相对步长 M^{-1/4}（隐式 warmup）
# ---------------------------------------------------------------
rel_step_one = np.ones_like(M)                  # α=1, λ=M^{-1/2}
rel_step_two = M ** -0.5                        # α=M^{1/2}, λ=1
rel_step_sym = M ** -0.25                       # α=M^{1/4}, λ=M^{-1/4}

# ---------------------------------------------------------------
# 关键数值
# ---------------------------------------------------------------
N_ref = 1000.0
M_ref = 2.0 * N_ref
alpha_sgd = M_ref ** 0.25
lambda_sgd = M_ref ** -0.25
alpha_adam = M_ref ** 0.5
lambda_adam = M_ref ** -0.5

print("=== DeepNet 量级分析（N=1000 层，矩阵总数 M=2N=2000）===")
print(f"未缩放时 ΔL/η = O(M)              : {M_ref:.1f}")
print(f"DeepNorm(SGD)  α=(2N)^(1/4), λ=(2N)^(-1/4): α={alpha_sgd:.5f}, λ={lambda_sgd:.5f}")
print(f"DeepNorm(Adam) α=(2N)^(1/2), λ=(2N)^(-1/2): α={alpha_adam:.5f}, λ={lambda_adam:.5f}")
print(f"缩放后 ΔL/η = O(1)，增量被压缩为原来的 1/{M_ref:.0f}")
print(f"三种取法的相对步长 Δθ/λ（N=1000）: 另解一={1.0:.5f}, "
      f"另解二={M_ref ** -0.5:.5f}, 对称解={M_ref ** -0.25:.5f}")

# ---------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

ax = axes[0]
ax.loglog(N, dL_naive, color='crimson', lw=2.2,
          label=r'No scaling: $\Delta L/\eta = O(2N)$')
ax.loglog(N, dL_sgd, '--', color='royalblue', lw=2.2,
          label=r'DeepNorm: $\Delta L/\eta = O(1)$')
ax.set_xlabel('Depth  N  (layers)')
ax.set_ylabel(r'Loss increment  $\Delta L/\eta$')
ax.set_title('Incremental explosion vs. depth')
ax.grid(True, which='both', ls=':', alpha=0.5)
ax.legend(fontsize=9)

ax = axes[1]
ax.loglog(N, rel_step_one, color='darkorange', lw=2.0,
          label=r'$\alpha=1,\ \lambda=M^{-1/2}$ (too fast)')
ax.loglog(N, rel_step_two, color='seagreen', lw=2.0,
          label=r'$\alpha=M^{1/2},\ \lambda=1$ (too slow)')
ax.loglog(N, rel_step_sym, color='purple', lw=2.4,
          label=r'$\alpha=M^{1/4},\ \lambda=M^{-1/4}$ (symmetric)')
ax.set_xlabel('Depth  N  (layers)')
ax.set_ylabel(r'Relative step  $\Delta\theta/\lambda$')
ax.set_title('Why the symmetric scaling is chosen')
ax.grid(True, which='both', ls=':', alpha=0.5)
ax.legend(fontsize=9)

fig.tight_layout()
fig.savefig('fig_05_02_deepnet_increment.png', dpi=150, bbox_inches='tight')
print("saved: fig_05_02_deepnet_increment.png")
