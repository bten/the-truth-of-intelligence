"""
流形上的最速下降：5. 对偶梯度下降
参考：苏剑林《流形上的最速下降：5. 对偶梯度下降》
      https://spaces.ac.cn/archives/11388

核心恒等式：核范数的梯度就是 msign
    grad_G ||G||_* = U V^T = msign(G),  G = U S V^T.
因此"解约束方程 tr(Theta^T Phi)=0"可转成"最小化核范数 ||G+lambda*Theta||_*"，
再用梯度下降求 lambda；Stiefel 情形同理，用对称矩阵 X 的梯度下降。

运行：python ch03_dual_gradient_descent.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

RNG = np.random.default_rng(0)
N, M = 8, 4
G = RNG.normal(size=(N, M))
Theta = RNG.normal(size=(N, M))


def msign(A):
    U, _, Vt = np.linalg.svd(A, full_matrices=False)
    return U @ Vt


def nuclear(A):
    return float(np.linalg.svd(A, compute_uv=False).sum())


# ---------- 1) 核范数梯度 = msign ----------
D = RNG.normal(size=(N, M))
D /= np.linalg.norm(D)
eps = 1e-6
fd = (nuclear(G + eps * D) - nuclear(G - eps * D)) / (2 * eps)
ana = float(np.sum(msign(G) * D))
print('=== 核范数梯度 ===')
print(f'  中心差分 {fd:.8f}, <msign(G),D> {ana:.8f}, 误差 {abs(fd-ana):.2e}')

# ---------- 2) Muon + 谱球面：dual GD ----------
def dual_spectral(lam):
    Phi = msign(G + lam * Theta)
    return np.trace(Theta.T @ Phi)          # = d/dlam ||G+lam Theta||_*


# g(lambda) 单调不减；用二分法给出参考根
lo, hi = -50.0, 50.0
for _ in range(200):
    mid = 0.5 * (lo + hi)
    if dual_spectral(mid) < 0:
        lo = mid
    else:
        hi = mid
lam_ref = 0.5 * (lo + hi)
print('=== 谱球面 ===')
print(f'  二分参考解 lambda* = {lam_ref:+.6f}, 约束违反 '
      f'{abs(dual_spectral(lam_ref)):.2e}')

lam, hist = 0.0, []
for _ in range(5000):
    Phi = msign(G + lam * Theta)
    lam -= 2e-3 * np.trace(Theta.T @ Phi)
    hist.append(abs(np.trace(Theta.T @ msign(G + lam * Theta))))
Phi_star = msign(G + lam * Theta)
print(f'  对偶GD lambda* = {lam:+.6f}, 约束违反 {abs(np.trace(Theta.T @ Phi_star)):.2e}')
print(f'  对偶目标 {nuclear(G + lam * Theta):.6f}, 参考目标 {nuclear(G + lam_ref * Theta):.6f}')

# ---------- 3) Muon + Stiefel：X 对称 ----------
def stiefel_dual(X):
    Phi = msign(G + W @ X)
    return W.T @ Phi + Phi.T @ W

# 构造一个列正交的 W
W, _ = np.linalg.qr(RNG.normal(size=(N, M)))
X = np.zeros((M, M))
hist_st = []
for _ in range(2000):
    R = stiefel_dual(X)
    X = X - 0.3 * R
    X = 0.5 * (X + X.T)
    hist_st.append(np.linalg.norm(stiefel_dual(X)))

Phi_w = msign(G + W @ X)
res = np.linalg.norm(W.T @ Phi_w + Phi_w.T @ W)
print('=== Stiefel 流形 ===')
print(f'  ||X-X^T||_F = {np.linalg.norm(X-X.T):.2e}')
print(f'  ||W^T Phi + Phi^T W||_F = {res:.2e}')
print(f'  约束目标 tr(G^T Phi) = {np.trace(G.T @ Phi_w):.6f}, '
      f'unconstrained msign 目标 {np.trace(G.T @ msign(G)):.6f}')

# ---------- 图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
lams = np.linspace(lam_ref - 2, lam_ref + 2, 401)
vals = [dual_spectral(l) for l in lams]
axes[0].plot(lams, vals, label=r'$g(\lambda)=tr(\Theta^\top\Phi)$')
axes[0].axhline(0, color='k', lw=0.8)
axes[0].plot([lam], [dual_spectral(lam)], 'r*', ms=14, label='对偶 GD 解')
axes[0].set_xlabel(r'$\lambda$')
axes[0].set_ylabel('约束函数')
axes[0].set_title('(a) 谱球面：零点即约束解')
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].semilogy(hist, label='谱球面约束违反')
axes[1].semilogy(hist_st, label='Stiefel 约束违反')
axes[1].set_xlabel('迭代步')
axes[1].set_ylabel('约束违反（对数）')
axes[1].set_title('(b) 对偶梯度下降收敛')
axes[1].legend()
axes[1].grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('fig_03_03_dual_gradient.png', dpi=150)
plt.close()
print('图片已保存: fig_03_03_dual_gradient.png')
