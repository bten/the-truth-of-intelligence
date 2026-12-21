"""验证 NeuralPDE.jl / PINN 的数学核心：PDE 残差即损失，自动微分替代数值离散。

物理信息神经网络 (PINN, SciML/NeuralPDE.jl 的思想) 把微分方程解 u(x) 参数化为
可微函数 u_θ，把方程 N[u](x)=f(x) 的残差直接写成损失
    L(θ) = E_{x∈Ω} |N[u_θ](x) - f(x)|²,
其中 ∂u/∂x、∂²u/∂x² 由自动微分给出——不需要网格离散。

本脚本纯 NumPy 验证（NeuralPDE.jl 思想的 NumPy 复现，解析求导模拟自动微分）：
1. 解 Poisson 方程 -u''(x)=f(x), u(0)=u(1)=0，取解析解 u(x)=x(1-x)e^x，
   则 f(x)=x(3+x)e^x；试验函数 u_θ(x)=x(1-x)·Σ_{k=0}^{K-1} a_k x^k 自动满足边界；
2. 验证误差随基函数个数 K 单调下降（谱逼近的必然：光滑解指数收敛）；
3. 对比有限差分网格解：PINN 无网格、精度相当，却可在任意点连续求值。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

def u_exact(x):
    return x * (1 - x) * np.exp(x)

def rhs(x):  # -u'' = f
    return x * (3 + x) * np.exp(x)

# 试验函数 φ_k(x) = x^{k+1} - x^{k+2} = x(1-x)x^k，自动满足 u(0)=u(1)=0
def basis(x, K):
    x = np.atleast_1d(x)
    return np.stack([x ** (k + 1) - x ** (k + 2) for k in range(K)], axis=-1)

def basis_2nd(x, K):
    """解析二阶导（模拟自动微分）：φ_k'' = k(k+1)x^{k-1} - (k+1)(k+2)x^k"""
    x = np.atleast_1d(x)
    out = []
    for k in range(K):
        term1 = k * (k + 1) * x ** (k - 1) if k >= 1 else np.zeros_like(x)
        term2 = (k + 1) * (k + 2) * x ** k
        out.append(term1 - term2)
    return np.stack(out, axis=-1)

def solve_pinn(K, n_colloc=120):
    xc = np.linspace(0, 1, n_colloc)
    A = -basis_2nd(xc, K)      # -u'' = Σ a_k (-φ_k'')
    b = rhs(xc)
    a, *_ = np.linalg.lstsq(A, b, rcond=None)
    return a

xtest = np.linspace(0, 1, 300)
ue = u_exact(xtest)

print("=== PINN 基函数个数 K vs 最大误差 ===")
errors = []
for K in [1, 2, 3, 4, 6]:
    a = solve_pinn(K)
    up = basis(xtest, K) @ a
    err = np.abs(up - ue).max()
    errors.append(err)
    print(f"  K={K}: max|u_PINN - u_exact| = {err:.3e}")

print(f"误差随 K 单调下降? {all(errors[i] > errors[i+1] for i in range(len(errors)-1))}")
print(f"K=1→6 误差下降倍数 = {errors[0]/errors[-1]:.1f}×  (谱逼近/指数收敛)")

# 有限差分参照
def solve_fd(n=200):
    h = 1.0 / (n + 1)
    x = np.linspace(h, 1 - h, n)
    A = (-2 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)) / h ** 2
    uin = np.linalg.solve(A, -rhs(x))
    return x, uin

xfd, ufd = solve_fd()
err_fd = np.abs(ufd - u_exact(xfd)).max()
a = solve_pinn(6)
up = basis(xtest, 6) @ a
print(f"\n有限差分(200 网格) max 误差 = {err_fd:.3e}; PINN(K=6) = {np.abs(up-ue).max():.3e}")

res = -basis_2nd(xtest, 6) @ a - rhs(xtest)
print(f"PINN 残差 |−u''−f| 均值 = {np.abs(res).mean():.3e}  (应≈0)")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

ax = axes[0]
ax.plot(xtest, ue, 'k-', lw=2, label='解析解 x(1−x)e^x')
ax.plot(xtest, up, 'r--', lw=2, label='PINN (K=6)')
ax.plot(xfd, ufd, 'b:', lw=1.5, label='有限差分')
ax.set_title('PINN vs 解析解 vs 网格法'); ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = axes[1]
ks = [1, 2, 3, 4, 6]
ax.semilogy(ks, errors, 'o-', lw=2, color='tab:red')
ax.set_title('谱逼近：误差随基函数 K 下降'); ax.set_xlabel('K'); ax.grid(alpha=0.3, which='both')

ax = axes[2]
ax.plot(xtest, res, 'g-', lw=1.5)
ax.axhline(0, color='k', ls='--')
ax.set_title("PDE 残差 −u''−f ≈ 0"); ax.set_xlabel('x'); ax.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_05_06_pinn_residual.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"\n配图已保存: {out}")
