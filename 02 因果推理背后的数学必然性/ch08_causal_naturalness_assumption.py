# -*- coding: utf-8 -*-
"""8.7 因果发现的根基：忠实性原理与自然性假设
论文：Causal Discovery Grounding and the Naturalness Assumption (arXiv:2611.10388)

核心思想：
标准因果发现假设 DAG 的马尔可夫等价类可由观测分布的条件独立
（faithfulness 忠实性）破解到最简结构。但忠实性并非免费：它要求
参数"自然"（不 cusps 到恰好抵消的测度零集合）。论文研究：
  - 忠实性失效的集合在参数空间中测度为零，但可能靠近常见分布；
  - "自然性假设"即偏好那些在大范围参数内稳定的结构。

本脚本数值验证：
  1. 构造线性高斯 SCM，随机参数下几乎所有点都忠实（条件独立<->图分离一致）；
  2. 精确调到不忠实点（两条路径因果效应相消）时，d-分离与条件独立脱钩；
  3. 不忠实点在参数空间中测度为零（蒙特卡洛频率≈0）。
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
rng = np.random.default_rng(10388)

def partial_corr(x, y, z=None):
    if z is None:
        return np.corrcoef(x, y)[0, 1]
    X = np.column_stack([x, y])
    Z = np.column_stack([np.ones(len(x)), z])
    Rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    Ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return np.corrcoef(Rx, Ry)[0, 1]

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# 图结构: X1 -> X2 -> X3 与 X1 -> X3 (两条路径)
# 因果效应: total = a*b + c ; 不忠实点 a*b + c = 0
ax = axes[0]
b = 0.8
c_vals = np.linspace(-1.2, 0.4, 200)
for a in [0.5, 1.0]:
    total = a * b + c_vals
    ax.plot(c_vals, np.abs(total), label=f'a={a}, b={b}, 总效应=a*b+c')
ax.axvline(-0.4, color='k', ls='--', label='a=1: 不忠实点 c=-ab')
ax.axvline(-0.4, color='k', ls='--', alpha=.3)
ax.set_xlabel('直接效应 c'); ax.set_ylabel('|总因果效应|')
ax.set_title('(A) 不忠实点：效应恰好相消'); ax.legend(fontsize=8); ax.grid(alpha=.3)

# 蒙特卡洛：不忠实点测度为零
ax = axes[1]
N = 20000
a_s = rng.standard_normal(N); b_s = rng.standard_normal(N); c_s = rng.standard_normal(N)
total = a_s * b_s + c_s
# 判定"近似不忠实"：|total| < eps 且 X1与X3边缘相关成立
eps = 1e-3
unfaithful = np.abs(total) < eps
ax.hist(np.abs(total), bins=60, color='#1f77b4', alpha=.8)
ax.axvline(eps, color='#d62728', ls='--', lw=2, label=f'$\\varepsilon={eps}$')
ax.set_yscale('log')
ax.set_xlabel('|总效应|'); ax.set_ylabel('频数(log)')
ax.set_title(f'(B) 近不忠实频率={unfaithful.mean():.5f}≈0'); ax.legend(); ax.grid(alpha=.3)

# 忠实 vs 不忠实：条件独立检验
ax = axes[2]
n = 3000
# 忠实情形
X1 = rng.standard_normal(n)
X2 = 1.0 * X1 + rng.standard_normal(n)
X3 = 0.0 * X1 + 0.8 * X2 + rng.standard_normal(n)   # c=0, a*b=0.8 faithful
r_faith = partial_corr(X1, X3)
# 不忠实情形：总效应相消 c = -a*b = -0.8
X3b = -0.8 * X1 + 0.8 * X2 + rng.standard_normal(n)
r_unfaith = partial_corr(X1, X3b)
# 边缘相关
ax.bar(['忠实(总效应≠0)', '不忠实(总效应=0)'], [abs(np.corrcoef(X1,X3)[0,1]), abs(np.corrcoef(X1,X3b)[0,1])], color=['#2ca02c','#d62728'], alpha=.85)
ax.axhline(0.05, color='k', ls=':', label='相关≈0 阈值')
ax.set_ylabel('|corr(X1,X3)|'); ax.set_title('(C) 不忠实点产生"虚假独立"'); ax.legend(); ax.grid(alpha=.3, axis='y')
print(f'忠实情形总效应=0.8, 不忠实情形总效应≈0')
print(f'近不忠实频率 = {unfaithful.mean():.6f} (理论 0)')

plt.tight_layout()
out = os.path.join(HERE, 'fig_02_08_causal_naturalness.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
