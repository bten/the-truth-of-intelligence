# -*- coding: utf-8 -*-
"""把 Softmax+交叉熵推广到多标签：集合分解而不是 n 个二分类。

多标签损失
    L = log(1 + sum_{i in neg} e^{s_i}) + log(1 + sum_{j in pos} e^{-s_j})
      = log[(1 + sum_neg e^{s_i})(1 + sum_pos e^{-s_j})]
是 logsumexp 在"负类 vs 阈值 0"与"正类 vs 阈值 0"两侧的分解。
它对每个负类的梯度是 softmax([s_neg, 0]) 的分量，天然按 1/(1+sum e^{s}) 归一，
所以 n 很大时总梯度不会像 BCE 那样随负类数线性增长。
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["axes.unicode_minus"] = False
try:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
except Exception:
    pass

out_dir = os.path.dirname(os.path.abspath(__file__))


def logsumexp(v):
    m = np.max(v)
    return m + np.log(np.sum(np.exp(v - m)))


def ml_loss(s, pos):
    neg = ~pos
    return logsumexp(np.r_[s[neg], 0.0]) + logsumexp(np.r_[-s[pos], 0.0])


def ml_grad(s, pos):
    neg = ~pos
    g = np.empty_like(s)
    vn = np.r_[s[neg], 0.0]
    vp = np.r_[-s[pos], 0.0]
    pn = np.exp(vn - logsumexp(vn))
    pp = np.exp(vp - logsumexp(vp))
    g[neg] = pn[:-1]
    g[pos] = -pp[:-1]
    return g


def bce_sum(s, pos):
    return np.sum(np.where(pos, np.log1p(np.exp(-s)), np.log1p(np.exp(s))))


print("=== 多标签集合分解损失 ===")
n, k = 1000, 3
pos = np.zeros(n, dtype=bool)
pos[:k] = True
s = np.where(pos, 2.0, -1.0)

L_ml = ml_loss(s, pos)
L_bce = bce_sum(s, pos)
print("n=%d, k=%d, s_pos=2, s_neg=-1: ML=%.6f  BCE=%.6f  比值=%.4f"
      % (n, k, L_ml, L_bce, L_bce / L_ml))

g_ml = ml_grad(s, pos)
g_bce = np.where(pos, 1.0 / (1.0 + np.exp(s)), 1.0 / (1.0 + np.exp(-s)))
print("负类梯度总和：ML=%.6f  BCE=%.6f  比值=%.2f"
      % (np.sum(g_ml[~pos]), np.sum(g_bce[~pos]),
         np.sum(g_bce[~pos]) / np.sum(g_ml[~pos])))

# 与 log(1+sum_{i,j} e^{s_i-s_j}) 的差别只在两个一阶项
pair = np.log1p(np.sum(np.exp(s[~pos][:, None] - s[pos][None, :])))
print("成对形式=%.6f  ML=%.6f  差值=%.6f（差的是单侧项）" % (pair, L_ml, L_ml - pair))

# 分解恒等式
direct = np.log((1.0 + np.sum(np.exp(s[~pos]))) * (1.0 + np.sum(np.exp(-s[pos]))))
print("分解恒等式直接计算=%.12f  ML=%.12f  差=%.3e" % (direct, L_ml, abs(direct - L_ml)))

# 有限差分校验梯度
h = 1e-6
fd = np.zeros_like(s)
for i in range(n):
    sp = s.copy(); sp[i] += h
    sm = s.copy(); sm[i] -= h
    fd[i] = (ml_loss(sp, pos) - ml_loss(sm, pos)) / (2 * h)
print("有限差分最大误差=%.3e" % np.max(np.abs(fd - g_ml)))

# 负类数增大时：BCE 线性增长，ML 只对数增长
print("\n负类数扫描（k=3, s_pos=2, s_neg=-1）：")
for nn in [100, 1000, 10000]:
    pp = np.zeros(nn, dtype=bool); pp[:3] = True
    ss = np.where(pp, 2.0, -1.0)
    print("n=%5d  ML=%.6f  BCE=%.6f  比值=%.2f"
          % (nn, ml_loss(ss, pp), bce_sum(ss, pp),
             bce_sum(ss, pp) / ml_loss(ss, pp)))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
margins = np.linspace(-4, 8, 400)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

ax = axes[0]
ns = np.array([50, 100, 300, 1000, 3000, 10000])
ml_vals, bce_vals = [], []
for nn in ns:
    pp = np.zeros(nn, dtype=bool); pp[:3] = True
    ss = np.where(pp, 2.0, -1.0)
    ml_vals.append(ml_loss(ss, pp)); bce_vals.append(bce_sum(ss, pp))
ax.loglog(ns, bce_vals, "o-", lw=2, label="BCE 求和")
ax.loglog(ns, ml_vals, "o-", lw=2, label="多标签集合损失")
ax.set_xlabel("负类数 n")
ax.set_ylabel("损失")
ax.set_title("一个线性、一个对数")
ax.legend(fontsize=9)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
for kk in [1, 3, 10]:
    base = np.zeros(200, dtype=bool); base[:kk] = True
    vals = []
    for m in margins:
        s = np.where(base, 2.0, -1.0)
        s[~base] += m
        vals.append(ml_loss(s, base))
    ax.plot(margins, vals, lw=2, label="k=%d" % kk)
ax.set_xlabel("负类 logit 的平移量")
ax.set_ylabel("损失")
ax.set_title("负类整体平移时损失的变化")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_04_08_multilabel_softmax.png"), dpi=150)
print("\n图已保存：fig_04_08_multilabel_softmax.png")
