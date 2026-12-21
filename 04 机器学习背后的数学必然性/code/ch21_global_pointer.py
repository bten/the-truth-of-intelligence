# -*- coding: utf-8 -*-
"""
GlobalPointer：用 q^T k 打分矩阵把 NER 变成“n(n+1)/2 选 k”的多标签分类
  s_alpha(i, j) = q_{i,alpha}^T k_{j,alpha} = (W_{q,alpha} h_i)^T (W_{k,alpha} h_j)
  损失： log(1 + sum_{neg} e^{-s}) + log(1 + sum_{pos} e^{s})
  解码： 所有 s(i, j) > 0 的片段 t[i:j] 即类型 alpha 的实体，天然支持嵌套。
  本脚本在一句话上训练一组投影，让打分矩阵只在标注的实体首尾处为正。

参考：苏剑林《GlobalPointer：用统一的方式处理嵌套和非嵌套NER》
      https://spaces.ac.cn/archives/8373

运行：python ch21_global_pointer.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(8373)
n, D, d = 10, 8, 4                     # 序列长度、隐层维度、每个 head 的打分维度
H = rng.normal(size=(n, D))            # 编码器输出 h_1 ... h_n

# 目标：实体 (2,4) 与 (6,9)（允许嵌套：两者无交集，但机制同样支持嵌套）
targets = {(2, 4), (6, 9)}
mask = np.triu(np.ones((n, n), dtype=bool))          # 只考虑 i <= j
pos = np.zeros((n, n), dtype=bool)
for i, j in targets:
    pos[i, j] = True


def log1pexp_sum(v):
    """稳定计算 log(1 + sum exp(v))，并返回分流后的权重。"""
    m = max(0.0, v.max())
    e = np.exp(v - m)
    return m + np.log(np.exp(-m) + e.sum()), e / (np.exp(-m) + e.sum())


def loss_and_grad(A, B):
    Q, K = H @ A, H @ B
    S = Q @ K.T
    Sp, Sn = S[pos], S[mask & ~pos]
    ln, wn = log1pexp_sum(Sn)                 # log(1 + sum_neg e^{+s})
    lp, wp = log1pexp_sum(-Sp)                # log(1 + sum_pos e^{-s})
    loss = ln + lp
    # dL/dS：负类 +w_n，正类 -w_p
    G = np.zeros_like(S)
    G[pos] = -wp
    G[mask & ~pos] = wn
    dA = H.T @ (G @ K)
    dB = H.T @ (G.T @ Q)
    return loss, dA, dB, S


A = 0.1 * rng.normal(size=(D, d))
B = 0.1 * rng.normal(size=(D, d))
lr = 0.1
hist = []
for it in range(6000):
    loss, dA, dB, S = loss_and_grad(A, B)
    hist.append(loss)
    A -= lr * dA
    B -= lr * dB

loss, _, _, S = loss_and_grad(A, B)
pred = {(i, j) for i in range(n) for j in range(i, n) if S[i, j] > 0}
tp = len(pred & targets)
print('损失：初始 %.4f -> 最终 %.4f' % (hist[0], hist[-1]))
print('解码得到 %d 个实体，正类 %d 个，交集 %d 个' % (len(pred), len(targets), tp))
print('F1 = %.4f' % (2 * tp / (len(pred) + len(targets))))
print('正类最低打分 = %.4f，负类最高打分 = %.4f'
      % (min(S[p] for p in targets), max(S[i, j] for i in range(n) for j in range(n)
                                       if mask[i, j] and (i, j) not in targets)))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
im = ax[0].imshow(np.where(mask, S, np.nan), cmap='RdBu_r', vmin=-10, vmax=10)
for i, j in targets:
    ax[0].add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                  edgecolor='k', lw=2))
ax[0].set_xlabel('尾位置 j')
ax[0].set_ylabel('首位置 i')
ax[0].set_title('打分矩阵 s(i,j)，黑框为标注实体')
cb = plt.colorbar(im, ax=ax[0], fraction=0.046)
cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: '%g' % v))

ax[1].plot(hist, alpha=0.35, color='tab:blue', label='每步损失')
ema, cur = [], hist[0]
for v in hist:
    cur = 0.99 * cur + 0.01 * v
    ema.append(cur)
ax[1].plot(ema, color='tab:red', label='滑动平均')
ax[1].set_yscale('log')
ax[1].yaxis.set_major_formatter(FuncFormatter(lambda v, p: '%g' % v))
ax[1].set_xlabel('迭代步')
ax[1].set_ylabel('多标签交叉熵（对数）')
ax[1].set_title('正负两类的 log-sum-exp 同时下降')
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_04_21_gp_heatmap.png', dpi=130)
print('已保存 fig_04_21_gp_heatmap.png')
