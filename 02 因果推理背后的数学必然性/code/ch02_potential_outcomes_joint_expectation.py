# -*- coding: utf-8 -*-
"""2.7 潜在结果联合期望的识别与尖锐界：共单调性假设
论文：Identification and Bounding of Joint Expectation over Potential Outcomes (arXiv:2611.07536)

核心思想：
因果推断中 E[Y_1 Y_0]（两种潜在结果的联合期望）决定个体因果效应的
异质性方差 Var(Y_1-Y_0)，但 Y_1,Y_0 永不同时观测，故一般不可识别。
论文提出：
  - 共单调(comonotonicity)/反共单调假设下可识别；
  - 无假设时对两大类函数给出尖锐界(sharp bounds)，如
    E[Y1 Y0] 的 Fréchet-Hoeffding 界。

对二元结果：
  max(0, E[Y1]+E[Y0]-1) <= E[Y1 Y0] <= min(E[Y1], E[Y0])
这是 Copula 理论中 Fréchet 下界 max(0, a+b-1) 与上界 min(a,b) 的直接应用。
共单调假设把联合分布钉在Fréchet上界（最大耦合）。

本脚本数值验证：
  1. 蒙特卡洛验证 E[Y1 Y0] 落在 Fréchet 尖锐界内；
  2. 共单调耦合达到上界 min(E[Y1],E[Y0])；
  3. 由界推出因果效应方差 Var(Y1-Y0) 的上下界。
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
    return fm.FontProperties(family='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(7536)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# 1. Fréchet 界验证（多种边缘概率 p1, p0，不同 copula）
ax = axes[0]
p1, p0 = 0.6, 0.5
n = 5000
# 独立耦合
Y1i = rng.random(n) < p1
Y0i = rng.random(n) < p0
val_indep = (Y1i & Y0i).mean()
# 共单调：同一个 U
U = rng.random(n)
Y1c = U < p1; Y0c = U < p0
val_comono = (Y1c & Y0c).mean()
# 反共单调：U 与 1-U
Y1a = U < p1; Y0a = (1-U) < p0
val_counter = (Y1a & Y0a).mean()
lo = max(0, p1 + p0 - 1); hi = min(p1, p0)
ax.bar(['反共单调', '独立', '共单调'], [val_counter, val_indep, val_comono], color=['#d62728','#7f7f7f','#2ca02c'], alpha=.85)
ax.axhline(lo, color='k', ls='--', lw=2, label=f'Fréchet 下界 {lo:.2f}')
ax.axhline(hi, color='k', ls=':', lw=2, label=f'Fréchet 上界 {hi:.2f}')
ax.set_ylabel('$E[Y_1Y_0]$'); ax.set_title('(A) 尖锐界：共单调达上界'); ax.legend(fontsize=8); ax.grid(alpha=.3, axis='y')

# 2. 各种边缘概率下的界带
ax = axes[1]
p1s = np.linspace(0.05, 0.95, 30)
p0 = 0.5
los = np.maximum(0, p1s + p0 - 1); his = np.minimum(p1s, p0)
indep = p1s * p0
ax.fill_between(p1s, los, his, alpha=.25, color='#1f77b4', label='Fréchet 可行带')
ax.plot(p1s, los, 'r--', lw=2, label='下界 max(0,p1+p0-1)')
ax.plot(p1s, his, 'g--', lw=2, label='上界 min(p1,p0)')
ax.plot(p1s, indep, 'k-', lw=2, label='独立耦合')
ax.set_xlabel('$p_1=E[Y_1]$'); ax.set_ylabel('$E[Y_1Y_0]$')
ax.set_title('(B) 尖锐界可行带'); ax.legend(fontsize=8); ax.grid(alpha=.3)

# 3. 因果效应方差的界
ax = axes[2]
# Var(Y1-Y0) = E[Y1]+E[Y0]-2E[Y1Y0] - (E[Y1]-E[Y0])^2
base = p1 + p0 - (p1 - p0)**2
var_hi = base - 2*lo   # E[Y1Y0] 最小 -> 方差最大
var_lo = base - 2*hi   # E[Y1Y0] 最大 -> 方差最小
ax.bar(['方差下界', '方差上界'], [max(var_lo,0), var_hi], color=['#9467bd','#ff7f0e'], alpha=.85)
ax.set_ylabel('Var($Y_1-Y_0$)'); ax.set_title('(C) 异质性方差的尖锐界'); ax.grid(alpha=.3, axis='y')
print(f'Fréchet 界 [{lo:.2f}, {hi:.2f}]: 反共单调={val_counter:.3f}, 独立={val_indep:.3f}, 共单调={val_comono:.3f}')
print(f'Var(Y1-Y0) 界 [{max(var_lo,0):.3f}, {var_hi:.3f}]')

plt.tight_layout()
out = os.path.join(HERE, 'fig_02_02_potential_outcomes_joint.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
