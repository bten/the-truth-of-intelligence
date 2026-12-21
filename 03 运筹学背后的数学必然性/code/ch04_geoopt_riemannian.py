"""
geoopt 黎曼优化——流形约束下梯度与指数映射的必然性

依据仓库：geoopt/geoopt（Riemannian Adaptive Optimization Methods）
核心：
  当参数被约束在流形 M 上（单位球、双曲空间、正交矩阵/Stiefel），
  普通梯度下降 x ← x - η∇f 会离开流形（约束被破坏）。
  黎曼优化把更新搬到切空间 T_xM：
    黎曼梯度 grad_M f(x) = Proj_{T_xM}(∇f(x))   （欧氏梯度投影到切空间）
    更新沿测地线：x_{t+1} = Exp_x(-η·grad_M f(x))  （指数映射）
  这保证每一步都留在流形上——"约束即几何"的必然。

本脚本用纯 NumPy 在两个流形上验证：
  1) 单位球面 S^{n-1}：切空间投影 grad_M = ∇f - (x·∇f)x，
     指数映射（球面测地线）Exp_x(v) = cos(||v||)x + sin(||v||) v/||v||；
  2) 在球面上最小化一个函数，对比"普通梯度下降后投影回球面" vs "真正的黎曼梯度下降"，
     验证黎曼路径始终贴合测地线、目标单调下降且约束严格满足。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

rng = np.random.default_rng(31)

# ============ 球面几何工具 ============
def proj_tangent(x, v):
    """把向量 v 投影到 x 点的切空间：v - (v·x)x（x 单位向量）。"""
    return v - np.dot(v, x) * x

def exp_map_sphere(x, v):
    """球面指数映射（测地线）：Exp_x(v) = cos||v||·x + sin||v||·v/||v||。"""
    nv = np.linalg.norm(v)
    if nv < 1e-12:
        return x
    return np.cos(nv)*x + np.sin(nv)*(v/nv)

# 目标函数：在球面上最小化 -x·v_target（即把 x 推向 v_target 方向）
v_target = rng.normal(size=3); v_target /= np.linalg.norm(v_target)
def f(x):
    return -np.dot(x, v_target)
def grad_euclid(x):
    return -v_target   # 常数梯度

# ============ 1) 切空间投影验证 ============
x0 = rng.normal(size=3); x0 /= np.linalg.norm(x0)
g = grad_euclid(x0)
g_tan = proj_tangent(x0, g)
print(f"x0 范数 = {np.linalg.norm(x0):.6f}（应在单位球上）")
print(f"黎曼梯度与切空间正交性 |x0·grad_M| = {abs(np.dot(x0, g_tan)):.2e}（应≈0）")
print(f"欧氏梯度范数 = {np.linalg.norm(g):.4f}, 黎曼梯度范数 = {np.linalg.norm(g_tan):.4f}（投影后更小）")

# 指数映射保范验证
v_tan = 0.5 * g_tan / np.linalg.norm(g_tan)
x1 = exp_map_sphere(x0, v_tan)
print(f"指数映射后 |x1| = {np.linalg.norm(x1):.6f}（应=1，留在流形上）")

# ============ 2) 两种优化的对比 ============
def optimize_riemannian(x, steps=100, lr=0.1):
    xs, fs = [x.copy()], [f(x)]
    for _ in range(steps):
        gt = proj_tangent(x, grad_euclid(x))
        x = exp_map_sphere(x, -lr*gt)
        xs.append(x.copy()); fs.append(f(x))
    return np.array(xs), np.array(fs)

def optimize_euclid_then_project(x, steps=100, lr=0.1):
    """朴素做法：欧氏梯度步后投影回球面（不是测地线）。"""
    xs, fs = [x.copy()], [f(x)]
    for _ in range(steps):
        x = x - lr*grad_euclid(x)
        x = x/np.linalg.norm(x)   # 投影回球面
        xs.append(x.copy()); fs.append(f(x))
    return np.array(xs), np.array(fs)

xs_r, fs_r = optimize_riemannian(x0)
xs_e, fs_e = optimize_euclid_then_project(x0)
print(f"\n黎曼优化：f 从 {fs_r[0]:.4f} → {fs_r[-1]:.4f}，最终 |x|={np.linalg.norm(xs_r[-1]):.8f}")
print(f"欧氏+投影：f 从 {fs_e[0]:.4f} → {fs_e[-1]:.4f}，最终 |x|={np.linalg.norm(xs_e[-1]):.8f}")
print(f"黎曼单调下降（相邻差最大值≤0）：{(np.diff(fs_r)<=1e-10).all()}")

# 验证：球面测地线是"大圆"，点始终在 x0 与 v_target 张成的平面内
# 用初始切向方向量化路径是否沿测地线
plane_normal = np.cross(x0, v_target); plane_normal /= np.linalg.norm(plane_normal)
deviation_r = np.abs(xs_r @ plane_normal).max()
print(f"黎曼路径偏离测地平面最大 = {deviation_r:.2e}（应≈0，沿大圆）")

# ============ 绘图 ============
fig = plt.figure(figsize=(15, 4.5))

# 图1：3D 球面与两条优化路径
ax1 = fig.add_subplot(131, projection='3d')
phi = np.linspace(0, 2*np.pi, 40); theta = np.linspace(0, np.pi, 20)
PH, TH = np.meshgrid(phi, theta)
SX = np.sin(TH)*np.cos(PH); SY = np.sin(TH)*np.sin(PH); SZ = np.cos(TH)
ax1.plot_surface(SX, SY, SZ, alpha=0.15, color='cyan')
ax1.plot(xs_r[:,0], xs_r[:,1], xs_r[:,2], 'r-', lw=3, label='黎曼（测地线）')
ax1.plot(xs_e[:,0], xs_e[:,1], xs_e[:,2], 'b--', lw=2, label='欧氏+投影')
ax1.scatter(*v_target, color='g', s=80, marker='*', label='目标方向')
ax1.set_title('球面优化：黎曼路径沿大圆'); ax1.legend(fontsize=7)
ax1.set_xlabel('x'); ax1.set_ylabel('y'); ax1.set_zlabel('z')

# 图2：目标下降
ax2 = fig.add_subplot(132)
ax2.plot(fs_r, 'r-', lw=2, label='黎曼优化')
ax2.plot(fs_e, 'b--', lw=1.5, label='欧氏+投影')
ax2.set_xlabel('步数'); ax2.set_ylabel('$f(x)=-x\\cdot v_{target}$')
ax2.set_title('目标函数单调下降'); ax2.legend(); ax2.grid(alpha=0.3)

# 图3：约束满足（范数）
ax3 = fig.add_subplot(133)
ax3.plot(np.linalg.norm(xs_r, axis=1), 'r-', lw=2, label='黎曼')
ax3.plot(np.linalg.norm(xs_e, axis=1), 'b--', lw=1.5, label='欧氏+投影')
ax3.axhline(1.0, color='k', ls=':', lw=1, label='单位球约束')
ax3.set_xlabel('步数'); ax3.set_ylabel('$\\|x\\|$')
ax3.set_title('约束严格满足：始终在流形上'); ax3.legend(); ax3.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_03_04_geoopt_riemannian.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"\n配图已保存：{out}")
