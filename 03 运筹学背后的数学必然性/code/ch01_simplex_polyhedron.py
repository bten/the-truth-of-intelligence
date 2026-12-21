import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

def solve_simplex(c, A, b):
    m, n = A.shape
    tableau = np.zeros((m + 1, n + 1))
    tableau[:-1, :-1] = A
    tableau[:-1, -1] = b
    tableau[-1, :-1] = c
    
    trajectory = [(0.0, 0.0)]
    iteration = 0
    
    while True:
        reduced_costs = tableau[-1, :-1]
        if np.all(reduced_costs >= -1e-8):
            print(f"迭代 {iteration} 轮：所有检验数非负，已达全域极点最优解！")
            break
        pivot_col = np.argmin(reduced_costs)
        
        ratios = []
        for i in range(m):
            val = tableau[i, pivot_col]
            if val > 1e-8:
                ratios.append(tableau[i, -1] / val)
            else:
                ratios.append(np.inf)
        if np.all(np.isinf(ratios)):
            raise ValueError("线性规划目标值在可行域无下界 unbounded!")
        pivot_row = np.argmin(ratios)
        
        pivot_elem = tableau[pivot_row, pivot_col]
        tableau[pivot_row, :] /= pivot_elem
        for i in range(m + 1):
            if i != pivot_row:
                tableau[i, :] -= tableau[i, pivot_col] * tableau[pivot_row, :]
        
        iteration += 1
        cur_x = np.zeros(n)
        for j in range(2):
            col = tableau[:-1, j]
            if np.count_nonzero(np.isclose(col, 1.0)) == 1 and np.count_nonzero(np.isclose(col, 0.0)) == m - 1:
                row_idx = np.where(np.isclose(col, 1.0))[0][0]
                cur_x[j] = tableau[row_idx, -1]
        trajectory.append((cur_x[0], cur_x[1]))
    
    return tableau[-1, -1], trajectory

c_vec = np.array([-3.0, -5.0, 0, 0, 0, 0])
A_mat = np.array([
    [1.0, 2.0, 1, 0, 0, 0],
    [3.0, 2.0, 0, 1, 0, 0],
    [1.0, 0.0, 0, 0, 1, 0],
    [0.0, 1.0, 0, 0, 0, 1]
])
b_vec = np.array([14.0, 24.0, 7.0, 6.0])

opt_val, path = solve_simplex(c_vec, A_mat, b_vec)
print(f"最大化收益最优解目标 = {-opt_val:.2f}, 最优顶点位置 = {path[-1]}")

fig, ax = plt.subplots(figsize=(9.5, 6))

x1_g = np.linspace(0, 10, 400)
y1 = (14.0 - x1_g) / 2.0
y2 = (24.0 - 3.0 * x1_g) / 2.0
y3 = np.full_like(x1_g, 6.0)

ax.plot(x1_g, y1, 'k-', lw=1.5, label=r'约束1: $x_1 + 2x_2 \leq 14$')
ax.plot(x1_g, y2, 'k--', lw=1.5, label=r'约束2: $3x_1 + 2x_2 \leq 24$')
ax.axhline(6.0, color='k', ls=':', lw=1.5, label=r'约束3: $x_2 \leq 6$')
ax.axvline(7.0, color='gray', ls='-', lw=1.5, label=r'约束4: $x_1 \leq 7$')

y_feas = np.minimum(np.minimum(y1, y2), y3)
y_feas = np.where(x1_g <= 7.0, y_feas, 0)
ax.fill_between(x1_g, 0, np.maximum(0, y_feas), where=(x1_g <= 7.0), color='dodgerblue', alpha=0.2, label=r'凸多面体几何可行域 $\mathcal{P}$')

path_arr = np.array(path)
ax.plot(path_arr[:,0], path_arr[:,1], 'r-o', lw=3.0, markersize=8, zorder=5, label='单纯形换基轨迹')
ax.plot(path_arr[-1,0], path_arr[-1,1], 'm*', markersize=18, zorder=6, label=f'全域最优极点 ({path_arr[-1,0]:.1f}, {path_arr[-1,1]:.1f})')

ax.set_title('线性规划单纯形法底色：不在腹地盲搜，精准沿多面体边棱极点换基跃迁', fontsize=13)
ax.set_xlabel('决策变量 $x_1$', fontsize=11); ax.set_ylabel('决策变量 $x_2$', fontsize=11)
ax.set_xlim(-0.5, 9.5); ax.set_ylim(-0.5, 8.5)
ax.legend(loc='upper right'); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_03_01_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_03_01_01.png")