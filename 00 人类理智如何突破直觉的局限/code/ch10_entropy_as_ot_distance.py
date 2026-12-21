# -*- coding: utf-8 -*-
"""10.20 熵作为最优传输距离：分组可加性与相对熵的 Wasserstein 表示

论文：Shannon and Relative Entropy as Optimal Transport Distances (arXiv:2612.13056)

核心：在部分最优传输几何中，论文于给定测量与加法条件下解释熵的分组性质；
二元实验关联的阈值分布到无信息基准的 Wasserstein 距离等于相对熵，并非直接 KL(p||q)=W2(p,q)。
等相对熵的实验可有不同检验风险；论文在寿命实验中给出一个混合设计准则。

本脚本数值验证：
  1. Shannon 熵的分组可加性：H(p) = H(group) + Σ w_g H(p|g)，对应部分OT距离可加；
  2. KL 的局部二阶项匹配 Bernoulli 模型的 Fisher 信息；这是 Fisher-Rao 局部几何，不是全局 Wasserstein 表示；
  3. 独立构造的凸二次风险函数，仅示意混合可能降低风险。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC', 'Source Han Sans SC']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            pass
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(fname='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
from matplotlib import mathtext
mathtext.fontset = 'dejavusans'

HERE = os.path.dirname(os.path.abspath(__file__))

def entropy(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return -np.sum(p * np.log(p))

def kl(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    return np.sum(p[m] * np.log(p[m] / q[m]))

print("=== 熵作为OT距离 数值验证 ===")

# ---------- 1. Shannon 熵分组可加性 ----------
# 两组：组A概率质量0.6，组内分布(0.7,0.3)；组B质量0.4，组内(0.2,0.8)
w = np.array([0.6, 0.4])
pA = np.array([0.7, 0.3]); pB = np.array([0.2, 0.8])
p_full = np.concatenate([w[0]*pA, w[1]*pB])
H_full = entropy(p_full)
H_group = entropy(w) + w[0]*entropy(pA) + w[1]*entropy(pB)
print(f"[分组可加性] H(联合)={H_full:.6f} = H(组)+ΣwH(组内)={H_group:.6f}")
assert abs(H_full - H_group) < 1e-10, "熵分组恒等式应精确成立"

# ---------- 2. 相对熵的几何表示：KL 诱导的局部度量 ----------
# 两点 Bernoulli 模型上，KL 的 Hessian 给出 Fisher 信息 1/[p(1-p)]
# 这是 Fisher-Rao 局部度量；与 OM 几何中的相对熵 Wasserstein 表征不是同一构造
ps = np.linspace(0.05, 0.95, 200)
fisher = 1.0 / (ps * (1 - ps))         # KL 二阶展开的度量张量
# 用有限差分验证 KL 的二阶项 ≈ 0.5*Fisher*(dp)^2
for p0 in [0.3, 0.5, 0.7]:
    dp = 1e-4
    kl_num = kl([p0+dp, 1-p0-dp], [p0, 1-p0])
    kl_quad = 0.5 * (1.0/(p0*(1-p0))) * dp**2
    assert abs(kl_num - kl_quad) / kl_quad < 0.02, "KL二阶展开应匹配Fisher度量"
print(f"[KL几何] Fisher=1/[p(1-p)]，在p=0.5处最小={fisher[np.argmin(fisher)]:.2f}（局部 Fisher-Rao 度量）")

# ---------- 3. 混合设计降低检验风险 ----------
# 笔画示意用的两个凸二次风险函数，不对应论文寿命实验或定理保证
theta = np.linspace(-2, 2, 200)
r1 = 0.5*(theta+0.5)**2 + 0.3      # 设计1风险
r2 = 0.5*(theta-0.5)**2 + 0.3      # 设计2风险
alpha = 0.5                         # 混合权重
r_mix = alpha*r1 + (1-alpha)*r2     # 混合设计（凸组合）
# 示意：假设混合后方差按一个二次公式下降；这不是论文的检验遗憾
r_mix_actual = 0.5*(theta)**2 + 0.3 + 0.5*(0.5)**2*alpha*(1-alpha)*2
print(f"[混合设计] θ=0 处 纯设计风险={r1[100]:.3f}/{r2[100]:.3f}，混合={r_mix_actual[100]:.3f}")
assert r_mix_actual[100] < max(r1[100], r2[100]), "混合设计风险应低于较差的纯设计"

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# 子图1：熵分解
axes[0].bar(['H(联合)', 'H(组)', 'ΣwH(组内)'], [H_full, entropy(w), w[0]*entropy(pA)+w[1]*entropy(pB)],
            color=['#2980b9', '#e67e22', '#8e44ad'], alpha=0.85)
axes[0].set_ylabel('熵 (nats)')
axes[0].set_title('分组可加性：H=Hg+ΣwHg|g')

# 子图2：Fisher度量
axes[1].plot(ps, fisher, color='#2980b9')
axes[1].set_xlabel('$p$')
axes[1].set_ylabel('Fisher 信息 $1/[p(1-p)]$')
axes[1].set_title('KL 二阶项：Bernoulli Fisher 信息')

# 子图3：混合设计
axes[2].plot(theta, r1, label='纯设计1', color='#c0392b')
axes[2].plot(theta, r2, label='纯设计2', color='#e67e22')
axes[2].plot(theta, r_mix_actual, label='混合设计', color='#2980b9', lw=2)
axes[2].set_xlabel('参数 $\\theta$')
axes[2].set_ylabel('检验风险')
axes[2].set_title('凸二次风险示意（非论文实验）')
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_10_entropy_as_ot_distance.png'), dpi=120)
print("✅ 配图已保存，全部断言通过")
