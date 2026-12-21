"""
从谱范数梯度到谱权重衰减：∇_W ||W||_2 = u_1 v_1^T
参考：苏剑林《从谱范数梯度到新式权重衰减的思考》
      https://spaces.ac.cn/archives/10648

∇_W (1/2 ||W||_2^2) = σ_1 u_1 v_1^T = W v_1 v_1^T，
v_1 是 W^T W 最大特征值对应的特征向量，可用幂迭代以 (σ_2/σ_1)^{2t} 收敛。
运行：python ch06_spectral_weight_decay.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(53)


def make_matrix(n, m, spec):
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V, _ = np.linalg.qr(rng.standard_normal((m, m)))
    return U[:, :len(spec)] @ np.diag(spec) @ V[:, :len(spec)].T


n, m = 6, 5
W = make_matrix(n, m, [4.0, 3.0, 2.0, 1.0, 0.5])
U, s, Vh = np.linalg.svd(W, full_matrices=False)
u1, v1 = U[:, 0], Vh[0]
G_spec = np.outer(u1, v1)

# ---------- 1) 梯度公式的有限差分校验 ----------
def spec_norm(A):
    return np.linalg.svd(A, compute_uv=False)[0]


eps, G_fd = 1e-6, np.zeros_like(W)
for i in range(n):
    for j in range(m):
        E = np.zeros_like(W)
        E[i, j] = eps
        G_fd[i, j] = (spec_norm(W + E)**2 - spec_norm(W - E)**2) / (2 * eps)
err_grad = np.linalg.norm(G_fd - 2 * s[0] * G_spec) / np.linalg.norm(2 * s[0] * G_spec)
print("∇(||W||_2^2/2) 有限差分相对误差: %.2e" % err_grad)

# ---------- 2) σ1 u1 v1^T = W v1 v1^T ----------
err_id = np.linalg.norm(W @ np.outer(v1, v1) - s[0] * G_spec) / np.linalg.norm(s[0] * G_spec)
print("σ1 u1 v1^T = W v1 v1^T 的相对误差: %.2e" % err_id)

# ---------- 3) 幂迭代收敛速度 ----------
x = rng.standard_normal(m)
errs = []
for t in range(1, 61):
    x = W.T @ (W @ x)
    x = x / np.linalg.norm(x)
    errs.append(np.linalg.norm(x - (v1 if np.dot(x, v1) > 0 else -v1)))
errs = np.array(errs)
rate = (s[1] / s[0])**2
fit = np.polyfit(np.arange(5, 55), np.log(errs[4:54]), 1)[0]
print("幂迭代误差衰减率：实测 exp(%.4f)，理论 (σ2/σ1)^2 = %.4f" % (np.exp(fit), rate))

# ---------- 4) F 范数 WD vs 谱范数 WD ----------
Wf = W.copy()
Ws = W.copy()
eta_lam = 0.02
traj_f, traj_s = [], []
for _ in range(20):
    Wf = (1 - eta_lam) * Wf
    Uw, sw, Vhw = np.linalg.svd(Ws, full_matrices=False)
    Ws = Ws - eta_lam * sw[0] * np.outer(Uw[:, 0], Vhw[0])
    traj_f.append(np.linalg.svd(Wf, compute_uv=False)[:3])
    traj_s.append(np.linalg.svd(Ws, compute_uv=False)[:3])
traj_f, traj_s = np.array(traj_f), np.array(traj_s)
print("20 步后奇异值（F 范数 WD）: %s" % np.round(traj_f[-1], 4))
print("20 步后奇异值（谱范数 WD）: %s" % np.round(traj_s[-1], 4))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
ax.semilogy(np.arange(1, 61), np.maximum(errs, 1e-16), "o-", ms=3, label="power iteration")
ax.semilogy(np.arange(1, 61), errs[0] * rate**np.arange(60), "--",
            label="(sigma2/sigma1)^(2t)")
ax.set_xlabel("iteration")
ax.set_ylabel("||v_t - v_1||")
ax.set_title("Power iteration converges at the spectral gap rate")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
ax.plot(traj_f[:, 0], label="sigma1, F-norm WD")
ax.plot(traj_f[:, 1], label="sigma2, F-norm WD")
ax.plot(traj_s[:, 0], "--", label="sigma1, spectral WD")
ax.plot(traj_s[:, 1], "--", label="sigma2, spectral WD")
ax.set_xlabel("step")
ax.set_ylabel("singular value")
ax.set_title("Spectral WD only shrinks the top singular value")
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig_05_06_spectral_weight_decay.png", dpi=150)
print("图已保存：fig_05_06_spectral_weight_decay.png")
