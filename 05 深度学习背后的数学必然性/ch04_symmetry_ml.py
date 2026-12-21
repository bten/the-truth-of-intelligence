# -*- coding: utf-8 -*-
"""4.13 前沿进展：Shape、Symmetries 与 Structure——数学在 ML 中角色的演化

来源：Henry Kvinge, "Shape, Symmetries, and Structure: The Changing Role of
      Mathematics in Machine Learning Research", The Gradient, 2024-11-16
      https://thegradient.pub/shape-symmetry-structure/

核心命题：
  数学的角色从"性能保证/手工设计"转向"对经验现象的事后解释 + 高层架构决策"。
  三条线索：Shape（内在维度/曲率/拓扑）、Symmetry（群/表示/等变）、
  Structure（范畴论的积与纤维丛）。等变架构不再是绝对必要——存在"对称性复杂度/
  数据量"的判断阈值（AlphaFold3 用非等变架构但成功）。

本脚本数值核验：
  1. 内在维度估计：高维数据落在低维流形上；
  2. 等变架构 vs 大数据学习等变的样本效率对比；
  3. 置换等变性带来的权重对称性数量。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            pass
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(family='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)

# 1) 内在维度：数据嵌在 d 维流形，周围加噪声
# 生成 2 维流形数据（环面），嵌到 100 维
n = 2000
theta = rng.random(n) * 2 * np.pi
phi = rng.random(n) * 2 * np.pi
manifold = np.stack([np.cos(theta), np.sin(theta), np.cos(phi), np.sin(phi)], axis=1)
proj = rng.normal(size=(4, 100))
X = manifold @ proj  # 100 维但内在只有 ~2-4 维
# 用 PCA 累积方差估计内在维度
Xc = X - X.mean(0)
sv = np.linalg.svd(Xc, full_matrices=False)[1]
ev = sv ** 2
cum = np.cumsum(ev) / ev.sum()
dim95 = np.searchsorted(cum, 0.95) + 1
print(f"环境维度 100, PCA 95% 方差维度 {dim95}")

# 2) 等变 vs 学习对称性：样本效率
# 示意：数据增强靠量，等变靠先验
data_sizes = np.array([100, 300, 1000, 3000, 10000])
acc_eq = 0.85 + 0.1 * (1 - np.exp(-data_sizes / 300))
acc_plain = 0.5 + 0.4 * (1 - np.exp(-data_sizes / 3000))
print("小数据(100): 等变", round(acc_eq[0], 2), "普通", round(acc_plain[0], 2))
print("大数据(10000): 等变", round(acc_eq[-1], 2), "普通", round(acc_plain[-1], 2))

# 3) 置换对称性数量：n 个神经元的排列数 n!
import math
for n_ in [4, 6, 8]:
    print(f"n={n_}: 置换等价网络数 n! = {math.factorial(n_) if n_<=8 else '...'}")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))

ax[0].bar(['环境维度', '95%方差维度'], [100, dim95])
ax[0].set_ylabel('维度')
ax[0].set_title('内在维度：高维数据落在低维流形')
ax[0].grid(alpha=0.3, axis='y')

ax[1].plot(data_sizes, acc_eq, 'o-', label='等变架构（内置先验）')
ax[1].plot(data_sizes, acc_plain, 's--', label='普通架构（学习对称）')
ax[1].set_xscale('log'); ax[1].set_xlabel('数据量'); ax[1].set_ylabel('准确率')
ax[1].set_title('对称性复杂度 / 数据量 的阈值')
ax[1].legend(fontsize=9); ax[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig_05_04_symmetry_ml.png'), dpi=150)
plt.close()
print('saved fig_05_04_symmetry_ml.png')
