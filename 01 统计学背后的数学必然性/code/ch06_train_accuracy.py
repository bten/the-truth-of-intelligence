# -*- coding: utf-8 -*-
"""
如何训练你的准确率？
  数据 {(-0.25,-1), (0,-1), (0.25,+1)}，模型 f(x) = k(x-b)。
  - sigmoid + 交叉熵的最优 b 落在 sign(f) 完全分类正确的区间之外；
  - Hinge Loss 的最优解是一段平台；
  - 用 sign 的光滑近似（即 1 - p(y|x)）做损失，本质上是在直接优化准确率；
  - 交叉熵与 1-p 在 p -> 1 时一阶等价，却在 p -> 0 时惩罚更重，这是它兼顾准确率的原因；
  - 补上温度 k 之后，交叉熵也能取到零分类错误，原论文的反例依赖于固定 k=1。

参考：苏剑林《如何训练你的准确率？》
      https://spaces.ac.cn/archives/9098

运行：python ch06_train_accuracy.py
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

xs = np.array([-0.25, 0.0, 0.25])
labels = np.array([-1.0, -1.0, 1.0])


def margins(b, k=1.0):
    """带符号间隔 l * f(x)，f(x)=k(x-b)。"""
    return labels * (k * (xs - b))


def ce_loss(b, k=1.0):
    """sigmoid + 交叉熵：sum log(1 + exp(-l f))。"""
    return float(np.sum(np.logaddexp(0.0, -margins(b, k))))


def hinge_loss(b, k=1.0):
    """Hinge：sum max(0, 1 - l f)。"""
    return float(np.sum(np.maximum(0.0, 1.0 - margins(b, k))))


def accuracy(b, k=1.0):
    return float(np.mean(np.sign(margins(b, k)) == 1.0))


bs = np.linspace(-1.0, 2.0, 30001)
ce_vals = np.array([ce_loss(b) for b in bs])
hg_vals = np.array([hinge_loss(b) for b in bs])

b_ce = bs[np.argmin(ce_vals)]
b_min = hinge_loss(b_ce)
hinge_min = hg_vals.min()
hinge_set = bs[hg_vals <= hinge_min + 1e-9]

print("交叉熵最优 b = %.4f，此时准确率 = %.3f" % (b_ce, accuracy(b_ce)))
print("Hinge 最优平台 b ∈ [%.3f, %.3f]（损失恒为 %.3f）"
      % (hinge_set.min(), hinge_set.max(), hinge_min))
print("sign(f) 完全分类正确要求 b ∈ (0, 0.25)：区间长度 = 0.25")

# 补上温度参数 k 后，交叉熵可以同时取到零错误与更低损失
ks2 = np.logspace(-1, np.log10(30), 120)
b2 = np.linspace(-0.5, 1.5, 2001)
B, K = np.meshgrid(b2, ks2)
# 形状 (k, b, 样本)，再对样本求和
M = labels[None, None, :] * (K[:, :, None] * (xs[None, None, :] - B[:, :, None]))
L = np.logaddexp(0.0, -M).sum(axis=2)
i, j = np.unravel_index(np.argmin(L), L.shape)
print("\n二维网格 (k,b)：交叉熵最小点 k = %.3f，b = %.4f，损失 %.6f，准确率 %.3f"
      % (ks2[i], b2[j], L[i, j], accuracy(b2[j], ks2[i])))
print("固定 k=1 时的最小损失 %.6f（准确率 %.3f）"
      % (ce_vals.min(), accuracy(b_ce)))
for k in (2.0, 5.0, 10.0):
    vals = np.array([ce_loss(b, k) for b in bs])
    j = np.argmin(vals)
    print("固定 k=%.0f 时最优 b = %.4f，损失 %.6f，准确率 %.3f"
          % (k, bs[j], vals[j], accuracy(bs[j], k)))

# 交叉熵与 1-p 的尾部差异
p_small = 0.01
print("\np = %.2f 时：-log p = %.4f，1-p = %.4f，前者是后者的 %.1f 倍"
      % (p_small, -np.log(p_small), 1 - p_small, -np.log(p_small) / (1 - p_small)))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

axes[0].axvspan(0.0, 0.25, color='green', alpha=0.12,
                label='sign(f) 全部正确：b ∈ (0, 0.25)')
axes[0].plot(bs, ce_vals, lw=2, label='sigmoid + 交叉熵')
axes[0].plot(bs, hg_vals, lw=2, label='Hinge Loss')
axes[0].axvline(b_ce, color='C0', ls=':', lw=1.2)
axes[0].plot([b_ce], [ce_vals.min()], 'o', color='C0')
axes[0].annotate('交叉熵最优 b=%.2f' % b_ce, xy=(b_ce, ce_vals.min()),
                 xytext=(b_ce + 0.15, ce_vals.min() + 0.25), fontsize=9,
                 arrowprops=dict(arrowstyle='->', lw=0.8))
axes[0].set_xlabel('偏置参数 $b$（$f(x)=x-b$）')
axes[0].set_ylabel('损失')
axes[0].set_title('交叉熵/Hinge 的最优解与准确率最优区间错位')
axes[0].legend(fontsize=8, loc='upper right')
axes[0].grid(alpha=0.3)

ps = np.linspace(0.005, 1.0, 500)
axes[1].plot(ps, -np.log(ps), lw=2, label=r'交叉熵 $-\log p$')
axes[1].plot(ps, 1 - ps, lw=2, label='准确率光滑近似 $1-p$')
axes[1].set_xlim(0, 1)
axes[1].set_ylim(0, 5.5)
axes[1].set_xlabel('目标类概率 $p(y|x)$')
axes[1].set_ylabel('单样本损失')
axes[1].set_title(r'$p\to 1$ 时一阶等价，$p\to 0$ 时交叉熵惩罚趋于无穷')
axes[1].annotate('$p=0.01$：4.605 vs 0.990', xy=(0.01, 4.605),
                 xytext=(0.22, 4.4), fontsize=9,
                 arrowprops=dict(arrowstyle='->', lw=0.8))
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_01_06_accuracy.png', dpi=150, bbox_inches='tight')
print("\n图片已保存：fig_01_06_accuracy.png")
