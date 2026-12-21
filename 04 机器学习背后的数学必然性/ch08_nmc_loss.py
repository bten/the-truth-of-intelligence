# -*- coding: utf-8 -*-
"""
不成功的尝试：把多标签交叉熵推广到“n 个 m 分类”
  多标签损失：log(1 + sum_neg e^{s}) + log(1 + sum_pos e^{-s})
  两次尝试：
    (2) 类比式(1) 在 log 内做一阶截断：
        l = sum_j log(1 + sum_{i,k!=j} t_{i,j} e^{-s_{i,j}+s_{i,k}})
        硬标签可用，但软标签下 partial l / partial s = 0 没有显式解；
    (8) 先假定解 t = softmax(s)，倒推出 f(s) = s - mean(s)：
        l = sum_j log(1 + sum_i t_{i,j} e^{-s_{i,j}+mean_i})
        解析解成立，但硬标签时只要 s_j 高于均值损失就饱和，argmax 未必正确。
  本脚本数值验证上述三条结论，并量化“log 内求和对类别不平衡的压缩”。

参考：苏剑林《不成功的尝试：将多标签交叉熵推广到“n个m分类”上去》
      https://spaces.ac.cn/archives/9158

运行：python ch08_nmc_loss.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(9158)


def loss_series(s, t):
    """式(2)：类比推广（log 内一阶截断）。s, t 形状均为 (n, m)。"""
    diff = s[:, None, :] - s[:, :, None]          # s_{i,k} - s_{i,j}
    mask = ~np.eye(s.shape[1], dtype=bool)        # k != j
    term = t[:, :, None] * np.exp(diff) * mask
    return np.log1p(term.sum(axis=(0, 2))).sum()


def loss_reverse(s, t):
    """式(8)：从结果倒推，f(s_{i,j}) = s_{i,j} - mean_j。"""
    f = s - s.mean(axis=1, keepdims=True)
    return np.log1p((t * np.exp(-f)).sum(axis=0)).sum()


def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def num_grad(fn, s, t, h=1e-6):
    g = np.zeros_like(s)
    for i in range(s.shape[0]):
        for j in range(s.shape[1]):
            sp, sm = s.copy(), s.copy()
            sp[i, j] += h
            sm[i, j] -= h
            g[i, j] = (fn(sp, t) - fn(sm, t)) / (2 * h)
    return g


# ---- 结论 1：软标签解 t = softmax(s) 处，式(8) 的梯度严格为 0，式(2) 不为 0 ----
s = rng.normal(size=(18, 4))
t = softmax(s)
g8 = num_grad(loss_reverse, s, t)
g2 = num_grad(loss_series, s, t)
print('t=softmax(s) 处：式(8) 梯度最大绝对值 = %.3e，式(2) 为 %.3e'
      % (np.abs(g8).max(), np.abs(g2).max()))
print('t=softmax(s) 处：式(8) 损失 = %.6f，式(2) 损失 = %.6f'
      % (loss_reverse(s, t), loss_series(s, t)))

# ---- 结论 2：硬标签下式(8) 会“提前饱和”，argmax 错了也几乎不惩罚 ----
sh = np.array([[5.0, 6.0, 1.0, 1.0]])
th = np.array([[1.0, 0.0, 0.0, 0.0]])              # 真实类别是 0，但 argmax 是 1
print('s=[5,6,1,1]、标签为第 0 类时：式(2) = %.6f，式(8) = %.6f（argmax=%d）'
      % (loss_series(sh, th), loss_reverse(sh, th), sh.argmax()))

# ---- 结论 3：log 内求和对类别不平衡的压缩 ----
counts = np.array([1000.0, 10.0, 10.0])
m = len(counts)
s0 = np.zeros((1, m))
ce_per_class = counts * (np.log(m))                       # 每类总损失正比于样本数
log_per_class = np.log1p(counts * (m - 1))                # log 内求和后近似对数
print('类别样本数 1000:10:10 —— CE 的类贡献比 = %.2f，log 版 = %.2f'
      % (ce_per_class[0] / ce_per_class[1], log_per_class[0] / log_per_class[1]))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
cs = np.logspace(0, 3, 40)
ax[0].plot(cs, cs, label='softmax 交叉熵（正比于样本数）')
ax[0].plot(cs, np.log1p(cs * (m - 1)), label='log 内求和（近似对数）')
ax[0].set_xscale('log')
ax[0].set_yscale('log')
ax[0].set_xlabel('某一类的样本数 n_j')
ax[0].set_ylabel('该类对总损失的贡献')
ax[0].set_title('log 内求和自动压缩类别不平衡')
ax[0].legend()
ax[0].grid(alpha=0.3)

labels = ['式(2)\n类比推广', '式(8)\n结果倒推']
vals = [loss_series(sh, th), loss_reverse(sh, th)]
bars = ax[1].bar(labels, vals, color=['tab:blue', 'tab:red'], width=0.5)
ax[1].set_ylabel('损失值')
ax[1].set_title('argmax 错误（s=[5,6,1,1]，真类 0）时的惩罚')
for b, v in zip(bars, vals):
    ax[1].text(b.get_x() + b.get_width() / 2, v + 0.02, '%.3f' % v,
               ha='center', fontsize=10)
ax[1].set_ylim(0, max(vals) * 1.3)
ax[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_04_08_nmc_loss.png', dpi=130)
print('已保存 fig_04_08_nmc_loss.png')
