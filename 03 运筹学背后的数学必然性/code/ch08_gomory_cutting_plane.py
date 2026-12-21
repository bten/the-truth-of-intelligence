import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

from scipy.optimize import linprog

c = np.array([-1.0, -2.0])
A = np.array([
    [2.0, 3.0],
    [-2.0, 2.0]
])
b = np.array([14.0, 3.0])

res_lp = linprog(c, A_ub=A, b_ub=b, bounds=(0, None), method='highs')
x_lp = res_lp.x
print(f"1. 未加整数约束连续松弛 LP 最优极点 = ({x_lp[0]:.2f}, {x_lp[1]:.2f}) (极其严重的分数!)")

cut_A = np.array([[0.0, 1.0]])
cut_b = np.array([3.5])

A_cut = np.vstack([A, cut_A])
b_cut = np.append(b, cut_b)
res_cut = linprog(c, A_ub=A_cut, b_ub=b_cut, bounds=(0, None), method='highs')
x_cut = res_cut.x
print(f"2. 经过一刀 Gomory 割平面精准几何切皮后，新最优极点瞬间对齐归整 = ({x_cut[0]:.2f}, {x_cut[1]:.2f})!")

fig, ax = plt.subplots(figsize=(9.5, 6))
x1_g = np.linspace(0, 6, 400)
y1 = (14.0 - 2.0*x1_g)/3.0
y2 = (3.0 + 2.0*x1_g)/2.0
y_feas = np.minimum(y1, y2)
ax.fill_between(x1_g, 0, np.maximum(0, y_feas), color='lightskyblue', alpha=0.25, label=r'初始连续松弛多面体 $\mathcal{P}$')

for i in range(7):
    for j in range(5):
        if 2*i + 3*j <= 14 and -2*i + 2*j <= 3:
            ax.plot(i, j, 'ko', markersize=6, zorder=6)
ax.plot([], [], 'ko', markersize=6, label=r'合法正整数离散点格 $\mathcal{P} \cap \mathbb{Z}^2$')

ax.plot(x_lp[0], x_lp[1], 'ro', markersize=12, zorder=7, label=f'假连续极点 ({x_lp[0]:.2f}, {x_lp[1]:.2f})')

ax.axhline(3.5, color='crimson', ls='--', lw=2.8, zorder=8, label=r'Gomory 割平面一刀削除上空悬浮小数区 ($x_2 \leq 3.5$)')
ax.plot(x_cut[0], x_cut[1], 'm*', markersize=18, zorder=9, label=f'削皮对齐后真正整极点 ({x_cut[0]:.1f}, {x_cut[1]:.1f})')

ax.set_title('多面体外壳精密雕刻：Gomory 割一刀切除小数伪极点，不伤任一整数点', fontsize=13)
ax.set_xlabel('决策变量 $x_1$', fontsize=11); ax.set_ylabel('决策变量 $x_2$', fontsize=11)
ax.set_xlim(-0.2, 5.5); ax.set_ylim(-0.2, 4.8)
ax.legend(loc='lower left'); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_03_08_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_03_08_01.png")