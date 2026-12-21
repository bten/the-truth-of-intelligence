# -*- coding: utf-8 -*-
"""
如何度量数据的稀疏程度？
  - 最朴素的指标 S0 = 平均绝对值 / 最大绝对值；
  - 用 lp 范数光滑替代 max，得到 S1 = l1/(n*l2)，即 l1/l2 指标；
  - 核验齐次性、平移单调性、克隆不变性与异常值敏感性。

参考：苏剑林《如何度量数据的稀疏程度？》
      https://spaces.ac.cn/archives/9595

运行：python ch12_sparsity_measure.py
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

rng = np.random.default_rng(3)


def S0(x):
    """平均绝对值 / 最大绝对值：越小越稀疏。"""
    x = np.abs(x)
    return float(np.mean(x) / np.max(x))


def S1(x):
    """(l1/n)/l2：lp 范数光滑近似 max 后得到的指标。"""
    x = np.abs(x)
    return float(np.mean(x) / np.linalg.norm(x))


n = 8
onehot = np.zeros(n)
onehot[0] = 1.0
uniform = np.ones(n)
geom = 0.5 ** np.arange(n)
print("n=%d 时三种典型向量的指标：" % n)
for name, v in [("one-hot", onehot), ("均匀", uniform), ("等比衰减", geom)]:
    print("  %-8s S0=%.6f  S1=%.6f" % (name, S0(v), S1(v)))

# 1) 正齐次性：S(alpha*x) = S(x)
alphas = np.logspace(-3, 3, 13)
d0 = max(abs(S0(a * geom) - S0(geom)) for a in alphas)
d1 = max(abs(S1(a * geom) - S1(geom)) for a in alphas)
print("\n[齐次性] 13 个缩放因子上最大偏差：S0 %.2e，S1 %.2e" % (d0, d1))

# 2) 平移单调性：全体加正数，稀疏性降低（指标增大）
a1 = np.array([S1(geom + t) for t in (0.0, 0.5, 2.0, 10.0)])
a0 = np.array([S0(geom + t) for t in (0.0, 0.5, 2.0, 10.0)])
print("[平移] S0 序列：", np.round(a0, 6), " 单调递增 =", bool(np.all(np.diff(a0) > 0)))
print("[平移] S1 序列：", np.round(a1, 6), " 单调递增 =", bool(np.all(np.diff(a1) > 0)))

# 3) 克隆不变性：拼接自身
print("\n[克隆] S0 拼接前后比值 = %.6f（应为 1），S1 比值 = %.6f（应为 1/sqrt2=%.6f）"
      % (S0(np.r_[geom, geom]) / S0(geom), S1(np.r_[geom, geom]) / S1(geom), 1 / np.sqrt(2)))

# 4) 追加零元素
print("[补零] S0 比值 = %.6f（理论 %.6f），S1 比值 = %.6f（理论 %.6f）"
      % (S0(np.r_[geom, 0.0]) / S0(geom), n / (n + 1.0),
         S1(np.r_[geom, 0.0]) / S1(geom), n / (n + 1.0)))

# 5) 光滑性：让最大元素在 1 附近滑动，S0 在"换最大值"处出现折点
grid = np.linspace(0.98, 1.02, 81)
h = grid[1] - grid[0]
v0 = [S0(np.r_[x, 1.0, 0.5 * np.ones(6)]) for x in grid]
v1 = [S1(np.r_[x, 1.0, 0.5 * np.ones(6)]) for x in grid]
print("\n[光滑性] 最大元素滑动时，二阶差分最大值：S0 = %.3f，S1 = %.3e"
      % (np.max(np.abs(np.diff(v0, 2))) / h ** 2,
         np.max(np.abs(np.diff(v1, 2))) / h ** 2))

# 6) 异常值敏感性：把一个元素放大 100 倍
out = np.ones(n)
out[0] = 100.0
print("[异常值] 放大一个元素 100 倍：S0 降 %.2f%%，S1 降 %.2f%%（两者都不稳健）"
      % (100 * (1 - S0(out) / S0(np.ones(n))), 100 * (1 - S1(out) / S1(np.ones(n)))))

# 7) lp 范数对 max 的逼近：p 越大越接近 S0
print("\nlp 范数逼近 max（向量为 1..8 的排列）：")
x = np.arange(1.0, n + 1)
for p in (2, 4, 8, 16, 64):
    lp = np.linalg.norm(x, p)
    print("  p=%2d  lp/max=%.6f  S1p=%.6f" % (p, lp / np.max(x), np.mean(x) / lp))

# 7) 几何衰减率对指标的影响
rhos = np.linspace(0.05, 0.99, 60)
s0s = [S0(rho ** np.arange(n)) for rho in rhos]
s1s = [S1(rho ** np.arange(n)) for rho in rhos]

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
axes[0].plot(rhos, s0s, 'k-', label='S0 = mean/max')
axes[0].plot(rhos, s1s, 'b-', label='S1 = l1/(n l2)')
axes[0].set_xlabel('等比衰减率 rho')
axes[0].set_ylabel('稀疏度指标')
axes[0].set_title('两种指标随衰减率的变化')
axes[0].legend()
axes[0].grid(alpha=0.3)

labels = ['克隆', '补零', '放大100倍']
r0 = [S0(np.r_[geom, geom]) / S0(geom), S0(np.r_[geom, 0.0]) / S0(geom), S0(out) / S0(np.ones(n))]
r1 = [S1(np.r_[geom, geom]) / S1(geom), S1(np.r_[geom, 0.0]) / S1(geom), S1(out) / S1(np.ones(n))]
xx = np.arange(len(labels))
axes[1].bar(xx - 0.18, r0, 0.36, label='S0', color='k')
axes[1].bar(xx + 0.18, r1, 0.36, label='S1', color='tab:blue')
axes[1].axhline(1.0, color='r', ls='--', lw=1)
axes[1].set_xticks(xx, labels)
axes[1].set_ylabel('操作后 / 原指标')
axes[1].set_title('三种操作对指标的影响')
axes[1].legend()
axes[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_01_12_sparsity.png', dpi=150, bbox_inches='tight')
print("\n图片已保存：fig_01_12_sparsity.png")
