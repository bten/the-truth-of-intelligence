# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：两生物种群竞争模型——微分方程定性理论
复现 archives/3120 的 Lotka-Volterra 竞争模型：
  dx₁/dt = r₁x₁(1−x₁/N₁) − a₁x₁x₂
  dx₂/dt = r₂x₂(1−x₂/N₂) − a₂x₁x₂
用参数 r₁=0.1,1/N₁=0.002,a₁=1e-4; r₂=0.3,1/N₂=0.003,a₂=2e-4，
初值 (100,150)。分析平衡点、零增长线，并数值积分展示 x₁ 最终占优。
"""
import os
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

r1, invN1, a1 = 0.1, 0.002, 1e-4
r2, invN2, a2 = 0.3, 0.003, 2e-4

def model(t, X):
    x1, x2 = X
    dx1 = r1*x1*(1 - invN1*x1) - a1*x1*x2
    dx2 = r2*x2*(1 - invN2*x2) - a2*x1*x2
    return [dx1, dx2]

sol = solve_ivp(model, [0, 200], [100, 150], dense_output=True, max_step=0.5)
t = np.linspace(0, 200, 800)
X = sol.sol(t)
x1, x2 = X[0], X[1]
print("=" * 62)
print("种群竞争模型：x₁(t) 终值=%.3f, x₂(t) 终值=%.3f" % (x1[-1], x2[-1]))
# 共存平衡点：r₁(1−x₁/N₁)=a₁x₂, r₂(1−x₂/N₂)=a₂x₁
Amat = np.array([[r1*invN1, a1], [a2, r2*invN2]])
bvec = np.array([r1, r2])
xeq = np.linalg.solve(Amat, bvec)
print("  共存平衡点 (x₁*,x₂*)=(%.3f, %.3f)：与数值终值吻合" % tuple(xeq))
print("  N₁=%.0f, N₂=%.0f；此参数落入稳定共存区，x₁ 数量占优（%.0f>%.0f）" % (1/invN1, 1/invN2, xeq[0], xeq[1]))

# 零增长线：dx1=0 → x2 = r1(1−x1/N1)/a1 ; dx2=0 → x1 = r2(1−x2/N2)/a2
x1_line = np.linspace(0, 1/invN1, 200)
x2_null1 = r1*(1 - invN1*x1_line)/a1
x2_line = np.linspace(0, 1/invN2, 200)
x1_null2 = r2*(1 - invN2*x2_line)/a2
print("  零增长线：x₂=r₁(1−x₁/N₁)/a₁ 与 x₁=r₂(1−x₂/N₂)/a₂")

# --- 可视化 ---
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].plot(t, x1, label='x₁（增长慢、种内竞争小）', color='tab:blue')
axes[0].plot(t, x2, label='x₂（增长快、种内竞争大）', color='tab:red')
axes[0].set_xlabel('t'); axes[0].set_ylabel('种群数量'); axes[0].legend(fontsize=8)
axes[0].set_title('竞争动力学：x₁ 最终占优')

axes[1].plot(x1, x2, color='tab:green', lw=1.5)
axes[1].plot(x1[0], x2[0], 'o', color='k', label='初值(100,150)')
axes[1].plot(x1[-1], x2[-1], 's', color='r', label='终态')
axes[1].set_xlabel('x₁'); axes[1].set_ylabel('x₂'); axes[1].legend(fontsize=8)
axes[1].set_title('相平面轨迹')

axes[2].plot(x1_line, x2_null1, color='tab:blue', label='dx₁/dt=0')
axes[2].plot(x1_null2, x2_line, color='tab:red', label='dx₂/dt=0')
axes[2].plot(x1, x2, '--', color='gray', lw=1, label='轨迹')
axes[2].set_xlim(0, 600); axes[2].set_ylim(0, 600)
axes[2].set_xlabel('x₁'); axes[2].set_ylabel('x₂'); axes[2].legend(fontsize=8)
axes[2].set_title('零增长线与相轨迹')

plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_03_02_population_competition.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
