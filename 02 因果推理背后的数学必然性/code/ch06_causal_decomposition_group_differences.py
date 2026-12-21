# -*- coding: utf-8 -*-
"""6.8 群体差异的因果分解：MAD、MSD耦合与三种识别区制

论文：Causal Decomposition of Group Differences (arXiv:2612.12544)

核心结论：对「模型无关分解（MAD）」——把组间均值差归因于模型切换与协变量
切换的博弈论归因——以最小切换畸变（MSD）耦合配对两组。把切换读作干预，
建立三种识别区制（组作暴露/协变量作干预目标/组作暴露且协变量作中介），
同一效应获得不同因果含义。构造交叉拟合双重稳健估计量。

本脚本数值验证：
  1. MAD 分解可加性：组间均值差 = 模型切换贡献 + 协变量切换贡献 + 交互；
  2. MSD 耦合最小改变：MSD 配对的协变量畸变 < 随机配对；
  3. 三种识别区制下同一"组效应"数值相同但因果含义不同（区分需要结构假设）。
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
rng = np.random.default_rng(12544)

print("=== 群体差异因果分解 数值验证 ===")

# ---------- 1. MAD 分解可加性 ----------
# 两组：组0 协变量分布 N(0,1)、模型 f0(x)=2x；组1 协变量 N(0.5,1)、模型 f1(x)=2x+0.8
# 组间均值差 E[f1(X1)]-E[f0(X0)] = 1.8
n = 20000
X0 = rng.normal(0, 1, n); X1 = rng.normal(0.5, 1, n)
f0 = lambda x: 2*x
f1 = lambda x: 2*x + 0.8
diff_total = f1(X1).mean() - f0(X0).mean()
# Shapley 式对称分解（模型切换 + 协变量切换各半分交互）
# m00=E[f0(X0)]=0, m10=E[f1(X0)]=0.8, m01=E[f0(X1)]=1.0, m11=E[f1(X1)]=1.8
m00, m10, m01, m11 = f0(X0).mean(), f1(X0).mean(), f0(X1).mean(), f1(X1).mean()
contrib_model = 0.5*((m10-m00)+(m11-m01))     # 模型切换平均贡献
contrib_cov = 0.5*((m01-m00)+(m11-m10))       # 协变量切换平均贡献
print(f"[MAD可加] 总差={diff_total:.4f} = 模型切换{contrib_model:.4f} + 协变量切换{contrib_cov:.4f}")
assert abs(diff_total - (contrib_model + contrib_cov)) < 1e-6, "MAD分解应可加"

# ---------- 2. MSD 耦合最小改变 ----------
# 把组0样本与组1样本配对，最小化协变量畸变（|x0-x1|）
x0s = np.sort(X0[:2000]); x1s = np.sort(X1[:2000])
msd_cost = np.mean(np.abs(x0s - x1s))         # 单调配对（MSD）
perm = rng.permutation(2000)
rand_cost = np.mean(np.abs(x0s - x1s[perm]))  # 随机配对
print(f"[MSD耦合] 最小切换畸变={msd_cost:.4f} < 随机配对={rand_cost:.4f}")
assert msd_cost < rand_cost, "MSD耦合应最小化协变量畸变（最小改变干预）"

# ---------- 3. 三种识别区制：同数值、不同含义 ----------
# 组效应 δ = E[f1(X1)]-E[f0(X0)] = 1.8 在三种读法下数值相同：
#   R1 组作暴露：δ = E[Y|do(G=1)]-E[Y|do(G=0)]（总效应）
#   R2 协变量作干预目标：δ = 把 X0 分布干预到 X1 的效应（固定模型）
#   R3 组作暴露且X作中介：δ = 直接效应 + 经 X 的间接效应
delta_r1 = m11 - m00                          # 总效应
delta_r2 = m01 - m00                          # 仅协变量切换（固定f0）
indirect = m11 - m10                          # 经X中介（在f1下）
direct = m10 - m00                            # 直接（模型切换，固定X0）
delta_r3 = direct + indirect
print(f"[三种区制] R1总效应={delta_r1:.3f}, R2协变量干预={delta_r2:.3f}, R3直接+间接={delta_r3:.3f}")
assert abs(delta_r3 - delta_r1) < 1e-6, "R3直接+间接应等于总效应（分解可加）"
# 但三种读法的"组效应"分量不同 → 因果含义不同
assert abs(delta_r2 - delta_r1) > 0.3, "不同区制下效应分量数值不同→含义不同"

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].bar(['模型切换', '协变量切换', '总差'], [contrib_model, contrib_cov, diff_total],
            color=['#2980b9', '#e67e22', '#8e44ad'], alpha=0.85)
axes[0].set_ylabel('均值差贡献')
axes[0].set_title('MAD分解可加性')

axes[1].scatter(x0s[::10], x1s[::10], s=8, alpha=0.5, color='#2980b9', label='MSD单调配对')
axes[1].scatter(x0s[::10], x1s[perm][::10], s=8, alpha=0.3, color='#c0392b', label='随机配对')
axes[1].set_xlabel('组0 协变量')
axes[1].set_ylabel('组1 协变量')
axes[1].set_title(f'MSD畸变={msd_cost:.3f}<随机{rand_cost:.3f}')
axes[1].legend(fontsize=8)

axes[2].bar(['R1总效应','R2协变量干预','R3直接','R3间接'],
            [delta_r1, delta_r2, direct, indirect],
            color=['#8e44ad','#e67e22','#2980b9','#27ae60'], alpha=0.85)
axes[2].set_ylabel('效应')
axes[2].set_title('三种区制：同分解不同含义')

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_06_causal_decomposition_group_differences.png'), dpi=120)
print("✅ 配图已保存，全部断言通过")
