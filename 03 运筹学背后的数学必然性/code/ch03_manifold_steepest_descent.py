"""
流形上的最速下降（1-4）：超球面、Muon+正交、Stiefel、谱球面
参考：苏剑林系列文章
  1. SGD + 超球面        https://spaces.ac.cn/archives/11196
  2. Muon + 正交         https://spaces.ac.cn/archives/11215
  3. Muon + Stiefel      https://spaces.ac.cn/archives/11221
  4. Muon + 谱球面       https://spaces.ac.cn/archives/11241

统一框架：最小作用量原理
      min_{ΔW} L(W+ΔW)  s.t.  ρ(ΔW) <= η
  一阶近似后变成“在约束集上最大化 <G, Φ>”，不同范数/约束给出不同最速下降方向：
      L2 约束            -> SGD
      谱范数约束          -> Muon: Φ = msign(G)
      谱范数 + 正交约束    -> Φ = msign(G + W X)，X 由 W^T Φ 反对称确定
      谱范数 + 谱球面约束  -> Φ = msign(G + λ Θ)，λ 由 tr(Θ^T Φ)=0 确定

运行：python ch03_manifold_steepest_descent.py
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

rng = np.random.default_rng(0)


def msign(X):
    U, s, Vh = np.linalg.svd(X, full_matrices=False)
    return U @ np.diag(np.sign(s)) @ Vh


def sym(X):
    return 0.5 * (X + X.T)


def skew(X):
    return 0.5 * (X - X.T)


def dot(A, B):
    return float((A * B).sum())


# ---------------- 1) 超球面：SGD + 约束 ----------------
d = 6
w = rng.standard_normal(d)
w /= np.linalg.norm(w)
g = rng.standard_normal(d)
phi_sphere = g - (g @ w) * w
phi_sphere /= np.linalg.norm(phi_sphere)
eta = 0.1
tangent_err = abs(phi_sphere @ w)
retract_err = abs(np.linalg.norm(w - eta * phi_sphere) / np.sqrt(1 + eta ** 2) - 1)
print('=== 超球面 ===')
print(f'切向误差 <w,phi> = {tangent_err:.2e}；回缩后模长误差 = {retract_err:.2e}')

# ---------------- 2) 谱范数：Muon ----------------
n, m = 40, 20
G = rng.standard_normal((n, m)) / np.sqrt(m)
Phi = msign(G)
nuc = np.linalg.svd(G, compute_uv=False).sum()
val = dot(G, Phi)
print('\n=== 谱范数：Muon ===')
print(f'<G,msign(G)> = {val:.6f}，核范数 ||G||_* = {nuc:.6f}，差 = {abs(val - nuc):.2e}')
print(f'||msign(G)||_2 = {np.linalg.norm(Phi, 2):.6f}')

# ---------------- 3) 方阵 + 正交约束 ----------------
m2 = 12
W = np.linalg.qr(rng.standard_normal((m2, m2)))[0]
G2 = rng.standard_normal((m2, m2)) / np.sqrt(m2)
O = msign(skew(W.T @ G2))
eta = 0.05
orth_hist = []
w_cur = W.copy()
for _ in range(30):
    w_cur = w_cur @ (np.eye(m2) - eta * O) @ (
        np.eye(m2) - O.T @ O + O.T @ O / np.sqrt(1 + eta ** 2)
    )
    orth_hist.append(np.linalg.norm(w_cur.T @ w_cur - np.eye(m2)))
print('\n=== 方阵 + 正交 ===')
print(f'初值正交误差 {np.linalg.norm(W.T @ W - np.eye(m2)):.2e}')
print(f'30 步后正交误差 {orth_hist[-1]:.2e}')

# ---------------- 4) Stiefel（n > m） ----------------
n, m = 30, 10
W = np.linalg.qr(rng.standard_normal((n, m)))[0]
G = rng.standard_normal((n, m)) / np.sqrt(m)
X = -sym(W.T @ G)
obj_hist_st, tan_hist_st = [], []
for it in range(20):
    Z = G + W @ X
    U, s, Vh = np.linalg.svd(Z, full_matrices=False)
    Phi = U @ np.diag(np.sign(s)) @ Vh
    obj_hist_st.append(dot(G, Phi))
    tan_hist_st.append(np.linalg.norm(W.T @ Phi + Phi.T @ W))
    Q = Z.T @ Phi
    rhs = -2 * sym(Q @ W.T @ G)
    vals, V = np.linalg.eigh(Q)
    Xs = V.T @ rhs @ V
    Xs = Xs / (vals[:, None] + vals[None, :])
    X = V @ Xs @ V.T
print('\n=== Stiefel ===')
print(f'目标 <G,Phi> = {obj_hist_st[-1]:.6f}')
print(f'切向误差 ||W^T Phi + Phi^T W||_F = {tan_hist_st[-1]:.2e}')

# ---------------- 5) 谱球面 ----------------
n, m = 30, 10
W = rng.standard_normal((n, m))
W /= np.linalg.norm(W, 2)
G = rng.standard_normal((n, m)) / np.sqrt(m)
U, s, Vh = np.linalg.svd(W, full_matrices=False)
Theta = np.outer(U[:, 0], Vh[0, :])
lam = -dot(Theta, G) / dot(Theta, Theta)
obj_hist_ss, tan_hist_ss = [], []
for it in range(12):
    Z = G + lam * Theta
    Phi = msign(Z)
    obj_hist_ss.append(dot(G, Phi))
    tan_hist_ss.append(abs(dot(Theta, Phi)))
    Q = Z.T @ Phi
    Xmat = Theta.T @ Phi
    lam = (dot(Xmat, Q) - np.trace(Xmat) * np.trace(Q) / m - dot(Theta, G)) / dot(Theta, Theta)
print('\n=== 谱球面 ===')
print(f'目标 <G,Phi> = {obj_hist_ss[-1]:.6f}')
print(f'切向误差 |tr(Theta^T Phi)| = {tan_hist_ss[-1]:.2e}')
print(f'迭代 lambda = {lam:.6f}')

fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))

ax = axes[0, 0]
ax.plot(obj_hist_st, 'o-', label='Stiefel')
ax.plot(obj_hist_ss, 's--', label='谱球面')
ax.axhline(nuc, color='k', ls=':', label='核范数上界')
ax.set_xlabel('迭代步')
ax.set_ylabel(r'$\langle G,\Phi\rangle$')
ax.set_title('目标值单调逼近核范数上界')
ax.legend()
ax.grid(alpha=0.3)

ax = axes[0, 1]
ax.semilogy(tan_hist_st, 'o-', label='Stiefel 切向误差')
ax.semilogy(tan_hist_ss, 's--', label='谱球面切向误差')
ax.set_xlabel('迭代步')
ax.set_ylabel('约束违反')
ax.set_title('约束违反指数下降')
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1, 0]
ax.semilogy(orth_hist, 'o-')
ax.set_xlabel('更新步')
ax.set_ylabel(r'$\|W^TW-I\|_F$')
ax.set_title('方阵正交约束：回缩后的正交误差')
ax.grid(alpha=0.3)

ax = axes[1, 1]
labels = ['球面\n<w,phi>', 'Muon\n核范数差', 'Stiefel\n切向', '谱球面\n切向']
vals = [tangent_err, abs(val - nuc), tan_hist_st[-1], tan_hist_ss[-1]]
ax.bar(labels, vals)
ax.set_yscale('log')
ax.set_ylabel('残差')
ax.set_title('各约束的数值残差')
ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_03_03_manifold_steepest_descent.png', dpi=150)
print('\n图已保存：fig_03_03_manifold_steepest_descent.png')
