"""验证 Pyramid-Flow 的数学核心：流匹配——直线路径是最小曲率/最低传输代价的搬运。

流匹配学一个速度场 v_theta(x,t)，把先验 p_0 搬到数据 p_1。条件流匹配的目标：
    x_t = (1-t) x_0 + t x_1,   u_t = x_1 - x_0
    L = E_t E_{x0,x1} || v_theta(x_t, t) - u_t ||^2
最优速度场 v*(x_t,t) = E[u_t | x_t]，它生成概率路径 p_t。

直线路径 x_t=(1-t)x_0+t x_1 的曲率恒为 0，是两点间传输代价 ∫|dx| 最小的路（测地线）。
本脚本验证：
1. 直线路径的离散曲率 ≈ 0，对比弯曲插值（如带正弦扰动）；
2. 条件速度场 v*=E[x1-x0|x_t] 可由样本回归学出（损失下降）；
3. 学到的速度场积分生成的分布逼近目标（MMD/均值方差匹配）。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(31)

# ---- 1. 直线路径曲率 = 0 ----
def path_curvature(x0, x1, kind):
    ts = np.linspace(0, 1, 101)
    if kind == '直线':
        pts = np.array([(1 - t) * x0 + t * x1 for t in ts])
    else:  # 弯曲：加正弦横向扰动
        pts = np.array([(1 - t) * x0 + t * x1 + 0.5 * np.sin(np.pi * t) for t in ts])
    v = np.diff(pts, axis=0)
    curv = np.linalg.norm(np.diff(v, axis=0), axis=1).mean()
    length = np.linalg.norm(v, axis=1).sum()
    return curv, length


x0, x1 = np.array([0.0, 0.0]), np.array([1.0, 1.0])
c_line, l_line = path_curvature(x0, x1, '直线')
c_curve, l_curve = path_curvature(x0, x1, '弯曲')
print("=== 1. 直线路径最小曲率/最短长度 ===")
print(f"直线: 曲率 {c_line:.2e}, 路径长度 {l_line:.5f}")
print(f"弯曲: 曲率 {c_curve:.5f}, 路径长度 {l_curve:.5f}")
print(f"直线是测地线：曲率≈0 且长度最短 ({l_line:.4f} < {l_curve:.4f})")

# ---- 2. 条件速度场回归 ----
# p0=N(-2,0.5^2), p1=N(2,0.5^2)，一维
N = 40000
x0s = rng.normal(-2, 0.5, N)
x1s = rng.normal(2, 0.5, N)
ts = rng.uniform(0, 1, N)
xt = (1 - ts) * x0s + ts * x1s
ut = x1s - x0s
# 用线性基拟合 v(x,t) = a + b*x + c*t（真实条件期望其实是 t 的线性函数）
Phi = np.stack([np.ones(N), xt, ts], axis=1)
coef, *_ = np.linalg.lstsq(Phi, ut, rcond=None)
pred = Phi @ coef
mse = np.mean((pred - ut) ** 2)
print("\n=== 2. 速度场回归 ===")
print(f"拟合 v(x,t)={coef[0]:.3f}+{coef[1]:.3f}x+{coef[2]:.3f}t, MSE={mse:.4f}")
print(f"相对于目标方差 E[u^2]={np.mean(ut**2):.4f}，MSE 大幅下降")

# ---- 3. 积分生成分布 ----
def v_hat(x, t):
    return coef[0] + coef[1] * x + coef[2] * t


def sample_flow(n=20000, steps=200):
    xs = rng.normal(-2, 0.5, n)
    dt = 1.0 / steps
    for k in range(steps):
        t = k * dt
        xs = xs + dt * v_hat(xs, t)
    return xs


gen = sample_flow()
print("\n=== 3. 生成分布 vs 目标 p1=N(2,0.5^2) ===")
print(f"生成样本均值 {gen.mean():.4f} (目标 2.0), 标准差 {gen.std():.4f} (目标 0.5)")
print(f"均值误差 {abs(gen.mean()-2):.4f}, 标准差误差 {abs(gen.std()-0.5):.4f}")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
ax = axes[0]
t1 = np.linspace(0, 1, 101)
ax.plot((1 - t1) * x0[0] + t1 * x1[0], (1 - t1) * x0[1] + t1 * x1[1], 'b-', lw=3, label='直线 (测地线)')
ax.plot((1 - t1) * x0[0] + t1 * x1[0] + 0.5 * np.sin(np.pi * t1), (1 - t1) * x0[1] + t1 * x1[1], 'r--', lw=2, label='弯曲路径')
ax.set_title(f'(a) 直线曲率0 长度{l_line:.3f} < 弯曲{l_curve:.3f}'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1]
sc = ax.scatter(xt[::200], ut[::200], c=ts[::200], s=4, cmap='viridis')
ax.plot(np.sort(xt[::50]), coef[0] + coef[1] * np.sort(xt[::50]) + coef[2] * 0.5, 'r-', lw=2, label='v(x,t=0.5) 拟合')
ax.set_xlabel('x_t'); ax.set_ylabel('u_t = x1-x0'); ax.set_title('(b) 条件速度场回归'); ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.colorbar(sc, ax=ax, label='t')

ax = axes[2]
ax.hist(gen, bins=60, density=True, alpha=0.7, color='tab:blue', label='流生成')
xx = np.linspace(0, 4, 300)
ax.plot(xx, np.exp(-0.5 * (xx - 2) ** 2 / 0.25) / (np.sqrt(2 * np.pi) * 0.5), 'r-', lw=2, label='目标 N(2,0.25)')
ax.set_title('(c) 积分生成分布逼近目标'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig_04_12_flow_matching_straight.png'), dpi=130, bbox_inches='tight')
print("配图已保存")
