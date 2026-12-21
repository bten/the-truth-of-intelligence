"""费曼路径积分思想的发展（一）（二）（三）：作用量量子化与费曼图。
对应文章：archives/1844, 1846, 1849
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))  # 图片保存到脚本所在分册目录

# 1) 路径积分核 K(b,a) = ∫ D[x] e^{iS/hbar}，用离散路径求和近似（有限维）
hbar = 1.0
T = 1.0
N = 6  # 中间点数
xa, xb = 0.0, 1.0
npaths = 9  # 每条中间点取 9 个离散值
grid = np.linspace(-1.5, 2.5, npaths)
# 自由粒子作用量 S = m/2 ∫ xdot^2 dt；离散 S ≈ m/2 * sum (Δx)^2/Δt
m = 1.0
dt = T/(N+1)
from itertools import product
total = 0j
for mid in product(range(npaths), repeat=N):
    path = [xa] + [grid[i] for i in mid] + [xb]
    S = m/2*sum((path[i+1]-path[i])**2/dt for i in range(N+1))
    total += np.exp(1j*S/hbar)
# 归一化因子省略，只验证相位叠加的对称性
print('离散路径数 =', npaths**N, ' 幅度模 =', abs(total))

# 2) 经典路径：最小作用量直线 x(t)=xa+(xb-xa)t/T
t = np.linspace(0, T, 200)
xcl = xa + (xb-xa)*t/T
Scl = m/2*((xb-xa)/T)**2*T
print('经典作用量 S_cl =', Scl, '（直线路径）')

# 3) 作用量量子化：稳定相条件 δS=0 回到经典路径。
# 数值验证：给经典直线路径叠加 sin 形扰动，作用量随扰动幅度单调增大。
def action_of_path(path):
    return m/2*sum((path[i+1]-path[i])**2/dt for i in range(len(path)-1))
perts = np.linspace(0, 2, 50)
base = xa + (xb-xa)*np.linspace(0, 1, N+2)
reals = []
for A in perts:
    path = base + A*np.sin(np.pi*np.linspace(0, 1, N+2))
    reals.append(action_of_path(path))
print('偏离经典路径 A=0 时作用量最小 =', min(reals), '对应 A=0 处作用量 =', reals[0])

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
tt = np.linspace(0, 1, N+2)
rng = np.random.default_rng(7)
for _ in range(12):
    path = base + rng.normal(0, 0.3, N+2)
    path[0], path[-1] = xa, xb
    ax.plot(tt, path, alpha=.4)
ax.plot(tt, base, 'k-', lw=2.5, label='经典路径 δS=0')
ax.legend(); ax.grid(alpha=.3); ax.set_title('路径积分：全部路径叠加（1844/1846）')
ax = axes[1]
ax.plot(perts, reals, 'o-')
ax.set_xlabel('偏离幅度 A'); ax.set_ylabel('作用量 S')
ax.set_title('最小作用量 δS=0'); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig('fig_00_06_path_integral_history.png', dpi=120)
print('图片已保存 fig_00_06_path_integral_history.png')
