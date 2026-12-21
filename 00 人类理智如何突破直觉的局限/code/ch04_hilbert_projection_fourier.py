import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

x_grid = np.linspace(0, 2 * np.pi, 2000)
dx = x_grid[1] - x_grid[0]
true_square_wave = np.where(x_grid < np.pi, 1.0, -1.0)

def compute_hilbert_projection(target_f, max_order=15):
    a0 = (1.0 / np.pi) * np.sum(target_f) * dx * 0.5
    projected_f = np.full_like(x_grid, a0)
    orders_to_plot = [1, 3, 7, 15]
    history_projections = {}
    for k in range(1, max_order + 1):
        sin_basis = np.sin(k * x_grid)
        b_k = (1.0 / np.pi) * np.sum(target_f * sin_basis) * dx
        cos_basis = np.cos(k * x_grid)
        a_k = (1.0 / np.pi) * np.sum(target_f * cos_basis) * dx
        projected_f += a_k * cos_basis + b_k * sin_basis
        if k in orders_to_plot:
            history_projections[k] = projected_f.copy()
    return history_projections

projections = compute_hilbert_projection(true_square_wave, max_order=15)

fig, ax = plt.subplots(figsize=(10.5, 5.8))
ax.plot(x_grid, true_square_wave, 'k-', lw=3.0, label='无限维真实目标函数：非连续断跃方波 $f(x)$')

colors = ['orange', 'green', 'dodgerblue', 'crimson']
for idx, (order, proj_curve) in enumerate(projections.items()):
    l2_error = np.sqrt(np.sum((true_square_wave - proj_curve)**2) * dx)
    ax.plot(x_grid, proj_curve, lw=2.2, color=colors[idx],
            label=f'前 {order:2d} 阶希尔伯特正交基投影逼近 (误差 $\\|f - g^*\\| = {l2_error:.3f}$)')

ax.set_title('无限维希尔伯特空间正交投影定理实录：用内积罗盘精准切分逼近复杂函数', fontsize=13)
ax.set_xlabel('函数连续自变量定义域 $x \\in [0, 2\\pi]$', fontsize=11)
ax.set_ylabel('函数空间幅值空间 $f(x)$', fontsize=11)
ax.legend(loc='lower left')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_00_04_01.png', dpi=150)
plt.show()