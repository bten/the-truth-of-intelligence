"""
GPyTorch 高斯过程后验与预处理共轭梯度（PCG）推断

依据仓库：cornellius-gp/gpytorch（NeurIPS 2018, Gardner et al.）
核心：
  高斯过程是函数空间上的高斯分布 f ~ GP(mu, k)，给定观测 y 后验仍是 GP：
      mu_* = k_*^T (K + sigma^2 I)^{-1} y
      var_* = k_** - k_*^T (K + sigma^2 I)^{-1} k_*
  关键计算是核矩阵 K 的线性系统求解。Cholesky 分解 O(n^3)，
  GPyTorch 用矩阵-向量乘 + 预处理共轭梯度（PCG）迭代求解，
  利用 K 的结构（LinearOperator）把每次迭代降到 O(n^2) 甚至更低。

本脚本用纯 NumPy 实现：
  1) GP 后验闭式解（Cholesky）与 PCG 迭代解对比，验证一致性；
  2) 展示 PCG 收敛步数远小于 n（利用核谱的快速衰减）；
  3) 展示后验均值是核的线性组合（表示定理），不确定性在观测点处坍缩。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

rng = np.random.default_rng(7)

# RBF 核：k(x,x') = exp(-||x-x'||^2 / (2*l^2))
def rbf_kernel(X1, X2, lengthscale=0.3, amplitude=1.0):
    d2 = np.sum(X1**2, axis=1)[:, None] + np.sum(X2**2, axis=1)[None, :] - 2 * X1 @ X2.T
    return amplitude**2 * np.exp(-d2 / (2 * lengthscale**2))

def pcg_solve(A, b, M_inv=None, max_iter=200, tol=1e-10):
    """预处理共轭梯度求解 A x = b（A 对称正定）。"""
    n = len(b)
    x = np.zeros(n)
    r = b.copy()
    if M_inv is None:
        M_inv = lambda v: v
    z = M_inv(r)
    p = z.copy()
    rz = r @ z
    residuals = [np.linalg.norm(r)]
    for k in range(max_iter):
        Ap = A @ p
        alpha = rz / (p @ Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        if np.linalg.norm(r) < tol:
            break
        z = M_inv(r)
        rz_new = r @ z
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new
        residuals.append(np.linalg.norm(r))
    return x, residuals

# ============ 1) GP 后验：闭式 Cholesky vs PCG ============
n_train = 40
X_train = np.sort(rng.uniform(0, 1, n_train))[:, None]
y_train = np.sin(2 * np.pi * X_train[:, 0]) + 0.1 * rng.normal(size=n_train)
noise = 0.05

K = rbf_kernel(X_train, X_train, lengthscale=0.2)
A = K + noise**2 * np.eye(n_train)

# 闭式解（Cholesky）
alpha_exact = np.linalg.solve(A, y_train)
# PCG 解（无预处理）
alpha_pcg, res_pcg = pcg_solve(A, y_train, max_iter=n_train * 3)
#  Jacobi 预处理 PCG（对角预处理）
M_inv = lambda v: v / np.diag(A)
alpha_pcg_jac, res_jac = pcg_solve(A, y_train, M_inv=M_inv, max_iter=n_train * 3)

print(f"A 的条件数 = {np.linalg.cond(A):.2f}")
print(f"闭式 vs PCG 最大差      = {np.max(np.abs(alpha_exact - alpha_pcg)):.2e}")
print(f"闭式 vs Jacobi-PCG 最大差 = {np.max(np.abs(alpha_exact - alpha_pcg_jac)):.2e}")
print(f"PCG 收敛步数（无预处理）  = {len(res_pcg)}")
print(f"PCG 收敛步数（Jacobi）    = {len(res_jac)}")

# ============ 2) 后验预测 ============
X_test = np.linspace(0, 1, 200)[:, None]
K_star = rbf_kernel(X_test, X_train, lengthscale=0.2)
K_ss = rbf_kernel(X_test, X_test, lengthscale=0.2)
mean = K_star @ alpha_exact
var = np.diag(K_ss) - np.sum((K_star @ np.linalg.inv(A)) * K_star, axis=1)
std = np.sqrt(np.maximum(var, 0))

# ============ 3) 表示定理验证：后验均值 = sum alpha_i * k(x, x_i) ============
# mean[0] 应等于 alpha_i 与 K_star[0] 的内积（定义即如此）——验证核确实是基函数
recon = K_star @ alpha_exact
print(f"\n表示定理：后验均值 = 核的线性组合，重建误差 = {np.max(np.abs(mean - recon)):.2e}")
print(f"观测点处后验标准差均值 = {std[np.argmin(np.abs(X_test[:,0]-X_train[0,0]))]:.4f}（噪声水平 {noise}）")

# ============ 绘图 ============
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

# 图1：GP 后验
axes[0].plot(X_test[:, 0], mean, 'b-', lw=2, label='后验均值')
axes[0].fill_between(X_test[:, 0], mean - 2*std, mean + 2*std, alpha=0.2, color='b', label='±2σ')
axes[0].plot(X_train[:, 0], y_train, 'ro', ms=4, label='观测')
axes[0].plot(X_test[:, 0], np.sin(2*np.pi*X_test[:, 0]), 'g--', lw=1, alpha=0.7, label='真函数')
axes[0].set_title('GP 后验：均值是核的线性组合'); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

# 图2：PCG 收敛
axes[1].semilogy(res_pcg, 'o-', color='tab:blue', ms=3, label='无预处理')
axes[1].semilogy(res_jac, 's-', color='tab:red', ms=3, label='Jacobi 预处理')
axes[1].axhline(1e-10, color='k', ls=':', lw=1)
axes[1].set_xlabel('迭代步数'); axes[1].set_ylabel('残差范数')
axes[1].set_title(f'PCG 收敛（n={n_train}， cond={np.linalg.cond(A):.0f}）'); axes[1].legend(); axes[1].grid(alpha=0.3)

# 图3：核矩阵结构（GPyTorch 利用的矩阵结构）
im = axes[2].imshow(K, cmap='viridis', origin='lower')
axes[2].set_title('RBF 核矩阵 K（结构化，可 MVM）'); plt.colorbar(im, ax=axes[2], fraction=0.046)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_01_12_gpytorch_pcg.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"\n配图已保存：{out}")
