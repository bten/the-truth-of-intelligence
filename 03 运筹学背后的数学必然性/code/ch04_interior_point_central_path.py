import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)
c = np.array([-4.0, -3.0])
A = np.array([
    [1.0, 1.0],
    [2.0, 1.0],
    [1.0, 0.0],
    [-1.0, 0.0],
    [0.0, -1.0]
])
b = np.array([8.0, 12.0, 5.0, -0.01, -0.01])

def run_interior_point(x_init, mu_init=5.0, decay=0.4, steps=12):
    x = x_init.copy()
    path = [x.copy()]
    mu = mu_init
    
    for _ in range(steps):
        for _ in range(5):
            slack = b - A @ x
            if np.any(slack <= 0):
                break
            grad = c + mu * (A.T @ (1.0 / slack))
            Hessian = mu * (A.T @ np.diag(1.0 / (slack**2)) @ A)
            dx = - np.linalg.solve(Hessian, grad)
            step_len = 1.0
            while np.any(b - A @ (x + step_len * dx) <= 1e-5):
                step_len *= 0.5
            x += step_len * dx
        path.append(x.copy())
        mu *= decay
    return np.array(path)

central_path = run_interior_point(np.array([2.0, 2.0]))

fig, ax = plt.subplots(figsize=(9.5, 6))

x1_g = np.linspace(0, 7, 400)
y1 = 8.0 - x1_g
y2 = 12.0 - 2.0 * x1_g
y_feas = np.minimum(y1, y2)
y_feas = np.where(x1_g <= 5.0, y_feas, 0)

ax.fill_between(x1_g, 0, np.maximum(0, y_feas), where=(x1_g <= 5.0), color='mediumseagreen', alpha=0.18, label='多面体几何可行域 $\\mathcal{P}$')

ax.plot(x1_g, y1, 'k-', lw=1.2); ax.plot(x1_g, y2, 'k--', lw=1.2); ax.axvline(5.0, color='k', ls=':', lw=1.2)

ax.plot(central_path[:,0], central_path[:,1], 'b-s', lw=3.2, markersize=7, zorder=6, 
        label='对数障壁中心路径 Central Path (直接悬空穿透多面体腹地!)')
ax.plot(central_path[0,0], central_path[0,1], 'ko', markersize=10, zorder=7, label='起步中心点 (2.0, 2.0)')
ax.plot(central_path[-1,0], central_path[-1,1], 'r*', markersize=18, zorder=8, label=f'终极最优极点 ({central_path[-1,0]:.2f}, {central_path[-1,1]:.2f})')

ax.set_title('多项式时间内点法底色：用高压电网排斥边缘，沿中心路径极速绝杀', fontsize=13)
ax.set_xlabel('资源决策变量 $x_1$', fontsize=11); ax.set_ylabel('资源决策变量 $x_2$', fontsize=11)
ax.set_xlim(-0.3, 6.5); ax.set_ylim(-0.3, 6.5)
ax.legend(loc='upper right'); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_03_04_01.png', dpi=150)
plt.close()

print("图片已保存：fig_03_04_01.png")