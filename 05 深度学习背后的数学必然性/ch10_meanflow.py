"""
生成扩散模型漫谈（三十）：从瞬时速度到平均速度（MeanFlow）
参考：https://spaces.ac.cn/archives/10958
  - ReFlow 建模瞬时速度 v=dx/dt，Euler 求解时步长必须很小。
  - MeanFlow 改为区间平均速度 u=(1/(t-r))∫_r^t v dτ，可理论上一步生成。
  - 恒等式 v=u+(t-r)(v·∂_x u+∂_t u) 给出可训练的损失。
运行：python ch10_meanflow.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm

plt.rcParams['axes.unicode_minus'] = False

RNG = np.random.default_rng(0)
A = np.array([[-0.5, 1.8], [-1.8, -0.5]])   # 旋转 + 收缩，轨迹是螺旋线
I = np.eye(2)


def flow_back(x, d):
    """dx/dt = A x 的精确反向流：x(t-d) = expm(-A d) x(t)。"""
    return x @ expm(-A * d).T


def v_exact(x):
    """瞬时速度 v(x,t) = A x。"""
    return x @ A.T


def u_exact(x, r, t):
    """区间 [r,t] 上的精确平均速度 u=(x_t-x_r)/(t-r)。"""
    d = t - r
    return (x - flow_back(x, d)) / d


# ---------- 1) 恒等式 v = u + (t-r)(v·∂_x u + ∂_t u) 的数值校验 ----------
x0 = RNG.normal(size=2) * 0.7
r0, t0, h = 0.2, 0.9, 1e-6
u = u_exact(x0, r0, t0)
v = v_exact(x0)
jvp = (u_exact(x0 + h * v, r0, t0) - u_exact(x0 - h * v, r0, t0)) / (2 * h)
du_dt = (u_exact(x0, r0, t0 + h) - u_exact(x0, r0, t0 - h)) / (2 * h)
identity_err = np.linalg.norm(u + (t0 - r0) * (jvp + du_dt) - v) / np.linalg.norm(v)

# ---------- 2) 一步生成：Euler（瞬时速度）vs MeanFlow（平均速度） ----------
N = 20000
x1 = RNG.normal(size=(N, 2))              # t=1 的噪声
x0_true = flow_back(x1, 1.0)              # t=0 的目标样本（精确）

pred_euler = x1 - v_exact(x1) * 1.0       # 一步 Euler
pred_mf = x1 - u_exact(x1, 0.0, 1.0)      # 一步 MeanFlow（精确平均速度）


def rel_err(pred):
    return float(np.mean(np.linalg.norm(pred - x0_true, axis=1))
                 / np.mean(np.linalg.norm(x0_true, axis=1)))


def feat(x, d):
    """有限特征：x, Δx, Δ²x。真实的 M(Δ) 含 cos/sin，故这里必然有逼近误差。"""
    return np.hstack([x, d * x, d * d * x])


# "学到的"平均速度：500 个样本、有限特征的最小二乘
x_fit = RNG.normal(size=(500, 2))
d_fit = RNG.uniform(0.02, 1.0, size=500)
u_fit = np.vstack([u_exact(x_fit[i:i + 1], 0.0, d_fit[i]) for i in range(len(d_fit))])
M, *_ = np.linalg.lstsq(feat(x_fit, d_fit.reshape(-1, 1)), u_fit, rcond=None)
pred_learned = x1 - feat(x1, np.ones((N, 1))) @ M

print('=== 恒等式校验 ===')
print(f'  ||v-[u+(t-r)(JVP+du/dt)]||/||v|| = {identity_err:.2e}')
print('=== 一步生成相对误差 ===')
print(f'  Euler (瞬时速度)        : {rel_err(pred_euler):.4f}')
print(f'  MeanFlow (精确平均速度)  : {rel_err(pred_mf):.2e}')
print(f'  MeanFlow (有限特征回归)  : {rel_err(pred_learned):.4f}')

# ---------- 3) 误差随 NFE 的变化 ----------
nfe_list = [1, 2, 4, 8, 16, 32]
err_euler, err_mf = [], []
for n in nfe_list:
    xa = x1.copy()
    for k in range(n):
        xa = xa - v_exact(xa) * (1.0 / n)
    err_euler.append(rel_err(xa))

    xb = x1.copy()
    for k in range(n):
        ta, tb = 1.0 - k / n, 1.0 - (k + 1) / n
        xb = xb - u_exact(xb, tb, ta) * (ta - tb)
    err_mf.append(rel_err(xb))

print('=== 误差 vs NFE ===')
for i, n in enumerate(nfe_list):
    print(f'  NFE={n:2d}: Euler={err_euler[i]:.3e}, MeanFlow={err_mf[i]:.2e}')

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
xa = np.array([1.0, 0.35]); pts = [xa]
for _ in range(10):
    xa = xa - v_exact(xa) * 0.1
    pts.append(xa)
pts = np.array(pts)
fine = np.array([flow_back(np.array([1.0, 0.35]), s) for s in np.linspace(0, 1, 200)])
axes[0].plot(fine[:, 0], fine[:, 1], 'k-', lw=2, label='exact trajectory')
axes[0].plot(pts[:, 0], pts[:, 1], 'o--', color='tab:red', ms=3, label='Euler, 10 steps')
axes[0].scatter(*fine[-1], marker='*', s=190, color='tab:green', label='MeanFlow, 1 step')
axes[0].scatter(pts[-1, 0], pts[-1, 1], marker='x', s=90, color='tab:red', label='Euler, 1 step')
axes[0].set_xlabel('x'); axes[0].set_ylabel('y')
axes[0].set_title('(a) curved ODE trajectory')
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3); axes[0].axis('equal')
axes[1].loglog(nfe_list, err_euler, 'o-', label='Euler (instantaneous v)')
axes[1].loglog(nfe_list, np.maximum(err_mf, 1e-16), 's-', label='MeanFlow (mean u, exact)')
axes[1].set_xlabel('NFE'); axes[1].set_ylabel('relative error')
axes[1].set_title('(b) one-step generation gap')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, which='both')
plt.tight_layout(); plt.savefig('fig_05_10_meanflow.png', dpi=150); plt.close()
print('图片已保存: fig_05_10_meanflow.png')
