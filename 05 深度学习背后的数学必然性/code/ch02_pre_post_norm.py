# -*- coding: utf-8 -*-
"""
第 2 章 2.9 前沿进展：Pre Norm 的效果为什么不如 Post Norm

Pre Norm : x_{t+1} = x_t + F_t(Norm(x_t))
Post Norm: x_{t+1} = Norm(x_t + F_t(x_t))

Pre Norm 展开后是 x_{t+1} = x_0 + Σ_{i<=t} F_i(Norm(x_i))，
每一项量级相当，于是 ||x_t|| ~ t（标量同向估计）或 ~√t（高维随机方向），
相邻两层归一化后的相对差随 t 衰减，导致 t 层与 t+1 层近似可以合并成"更宽"的一层。
Post Norm 每次都对和做归一化，||x_t|| 保持 O(√d)，层数才是"足秤"的。

本脚本用随机初始化前馈分支做 200 层模拟，输出：
  - fig_05_02_pre_post_norm.png：左图 ||x_t|| 随层数增长，右图相邻层相对差随 t 衰减。
"""

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

rng = np.random.default_rng(20240309)

D = 64          # 特征维度
DEPTH = 200     # 层数


def layernorm(x, eps=1e-5):
    return (x - x.mean()) / (x.std() + eps)


def make_branch():
    """一层残差分支 F(x) = W2 ReLU(W1 x)，He/Xavier 风格初始化。"""
    W1 = rng.normal(0.0, np.sqrt(2.0 / D), (D, D))
    W2 = rng.normal(0.0, np.sqrt(1.0 / D), (D, D))
    return lambda x: W2 @ np.maximum(W1 @ x, 0.0)


# 两种结构共用同一组随机分支（保证对比公平）
branches = [make_branch() for _ in range(DEPTH)]

# ------------------------- Pre Norm -------------------------
x = rng.normal(0.0, 1.0, D)
norms_pre, rel_pre = [], []
for t in range(DEPTH):
    x_new = x + branches[t](layernorm(x))
    rel_pre.append(np.linalg.norm(layernorm(x_new) - layernorm(x))
                   / np.linalg.norm(layernorm(x)))
    x = x_new
    norms_pre.append(np.linalg.norm(x))

# ------------------------- Post Norm ------------------------
x = rng.normal(0.0, 1.0, D)
norms_post, rel_post = [], []
for t in range(DEPTH):
    x_new = layernorm(x + branches[t](x))
    rel_post.append(np.linalg.norm(x_new - x) / np.linalg.norm(x))
    x = x_new
    norms_post.append(np.linalg.norm(x))

norms_pre = np.array(norms_pre)
norms_post = np.array(norms_post)
rel_pre = np.array(rel_pre)
rel_post = np.array(rel_post)

# 对 t>=5 的衰减做幂律拟合，得到衰减指数
tt = np.arange(5, DEPTH + 1, dtype=float)
slope_pre = np.polyfit(np.log(tt), np.log(rel_pre[4:]), 1)[0]
slope_post = np.polyfit(np.log(tt), np.log(rel_post[4:]), 1)[0]

print("=== Pre Norm vs Post Norm（d=64, 200 层）===")
print(f"层数 200 时 ||x_t||：Pre Norm = {norms_pre[-1]:8.3f}，Post Norm = {norms_post[-1]:8.3f}")
print(f"相邻层相对差（t=200）：Pre Norm = {rel_pre[-1]:.5f}，Post Norm = {rel_post[-1]:.5f}")
print(f"相对差的幂律衰减指数：Pre Norm ≈ t^{slope_pre:.3f}，Post Norm ≈ t^{slope_post:.3f}")
print(f"Pre Norm 的 ||x_t||/||x_0|| = {norms_pre[-1] / norms_pre[0]:.2f} 倍（深度被摊薄）")

# ---------------------------------------------------------------
# 绘图
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
t_axis = np.arange(1, DEPTH + 1)

ax = axes[0]
ax.plot(t_axis, norms_pre, color='crimson', lw=2.2, label='Pre Norm: $x_{t+1}=x_t+F(Norm(x_t))$')
ax.plot(t_axis, norms_post, color='royalblue', lw=2.2, label='Post Norm: $x_{t+1}=Norm(x_t+F(x_t))$')
ax.plot(t_axis, norms_pre[0] * np.sqrt(t_axis), 'k:', lw=1.4, label=r'$\propto \sqrt{t}$ reference')
ax.set_xlabel('Layer index  t')
ax.set_ylabel(r'Feature norm  $\|x_t\|_2$')
ax.set_title('Pre Norm accumulates, Post Norm stays bounded')
ax.grid(True, ls=':', alpha=0.5)
ax.legend(fontsize=9)

ax = axes[1]
ax.loglog(t_axis, rel_pre, color='crimson', lw=2.2, label=f'Pre Norm (slope {slope_pre:.2f})')
ax.loglog(t_axis, rel_post, color='royalblue', lw=2.2, label=f'Post Norm (slope {slope_post:.2f})')
ax.set_xlabel('Layer index  t')
ax.set_ylabel('Relative change between adjacent layers')
ax.set_title('Why Pre Norm depth is "diluted"')
ax.grid(True, which='both', ls=':', alpha=0.5)
ax.legend(fontsize=9)

fig.tight_layout()
fig.savefig('fig_05_02_pre_post_norm.png', dpi=150, bbox_inches='tight')
print("saved: fig_05_02_pre_post_norm.png")
