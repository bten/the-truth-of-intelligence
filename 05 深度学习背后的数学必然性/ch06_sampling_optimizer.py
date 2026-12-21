"""从采样看优化：可导与不可导目标共享同一个 Gibbs 更新分布。

定义参数增量 Δθ 的分布

    p(Δθ|θ) ∝ exp( -(l(θ+Δθ)-l(θ)) / α ),      Δθ* = E[Δθ].

本脚本核对：
1) 对二次目标，p 是高斯的，均值严格等于牛顿步 -H^{-1}g；
2) 对线性目标 + 球约束，均值方向恒为 -g，模长随 α 从 ε 单调降到 0；
3) 对不可导的 L1 指标，用可导二次近似做提议分布 q 的重要性采样，
   在同样样本数下把估计误差压到"无指引"提议的几分之一。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(7521)

# ---------- 1. 二次目标：Gibbs 均值 = 牛顿步 ----------
A = np.array([[3.0, 1.0], [1.0, 2.0]])
bb = np.array([-1.0, 0.5])
theta0 = np.array([0.8, -0.4])
g = A @ theta0 + bb
newton = -np.linalg.solve(A, g)

alpha_q = 0.4
N = 300000
L_chol = np.linalg.cholesky(alpha_q * np.linalg.inv(A))
eps = rng.normal(size=(N, 2))
samples = newton + eps @ L_chol.T
mean_mc = samples.mean(axis=0)
print(f"Newton step = {np.round(newton, 9).tolist()}")
print(f"Gibbs MC mean (N={N}) = {np.round(mean_mc, 9).tolist()}")
print(f"max |MC - Newton| = {np.max(np.abs(mean_mc-newton)):.3e}")

# ---------- 2. 线性 + 球约束：方向恒为 -g，模长随 α 变 ----------
gg, eps_ball = 1.0, 0.5


def ball_mean(alpha):
    x = gg * eps_ball / alpha
    return alpha / gg - eps_ball / np.tanh(x)


alphas = np.array([0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0])
means = np.array([ball_mean(a) for a in alphas])
print("alpha sweep:", alphas.tolist())
print("ball-constrained mean:", np.round(means, 6).tolist())
print(f"cos(direction, -g) at alpha=0.1: {-np.sign(means[2]):.1f}")
print(f"|mean| at alpha->0: {abs(means[0]):.6f} (bound {eps_ball}), at alpha=5: {abs(means[-1]):.6f}")

# ---------- 3. 不可导指标 + 重要性采样 ----------
theta_star = np.array([0.3, -0.2])
theta_c = np.array([0.9, 0.6])          # 当前参数
d = theta_c - theta_star


def metric(x):
    """L1 指标：不可导（在 theta_star 处有尖点）。"""
    return np.abs(x[0] - theta_star[0]) + np.abs(x[1] - theta_star[1])


def surrogate_grad(x):
    """可导二次代理 l~ = 0.5||x - theta*||^2 的梯度。"""
    return x - theta_star


def laplace_mean_1d(dd, alpha):
    """截断拉普拉斯 p(u) ∝ exp(-|u|/alpha), u > -dd 的均值。"""
    hi = dd + 12.0 * alpha
    u = np.linspace(-dd, hi, 200000)
    w = np.exp(-np.abs(u) / alpha)
    return float(np.sum(u * w) / np.sum(w))


alpha = 0.3
ref = np.array([laplace_mean_1d(d[i], alpha) - d[i] for i in range(2)])
print(f"reference Gibbs mean (L1 metric, alpha={alpha}) = {np.round(ref, 6).tolist()}")


def is_estimate(n, mu_q, sigma, repeats=200):
    de = []
    ess = []
    for _ in range(repeats):
        delta = mu_q + sigma * rng.normal(size=(n, 2))
        dl = np.array([metric(theta_c + dd) - metric(theta_c) for dd in delta])
        log_q = -0.5 * np.sum(((delta - mu_q) / sigma) ** 2, axis=1)
        logw = -dl / alpha - log_q
        logw -= logw.max()
        w = np.exp(logw)
        w /= w.sum()
        est = w @ delta
        de.append(np.linalg.norm(est - ref) / np.linalg.norm(ref))
        ess.append(1.0 / np.sum(w ** 2))
    return float(np.mean(de)), float(np.mean(ess))


mu_guided = -surrogate_grad(theta_c)
sigma = 0.3
ns = [4, 16, 64, 256]
guided_err, guided_ess = [], []
plain_err, plain_ess = [], []
for n in ns:
    e1, s1 = is_estimate(n, mu_guided, sigma)
    e2, s2 = is_estimate(n, np.zeros(2), sigma)
    guided_err.append(e1)
    guided_ess.append(s1)
    plain_err.append(e2)
    plain_ess.append(s2)

print("n sweep:", ns)
print("guided q  rel-err:", np.round(guided_err, 6).tolist(),
      " ESS:", np.round(guided_ess, 2).tolist())
print("plain q   rel-err:", np.round(plain_err, 6).tolist(),
      " ESS:", np.round(plain_ess, 2).tolist())

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
ax.quiver(0, 0, newton[0], newton[1], angles="xy", scale_units="xy", scale=1,
          color="#2b6cb0", label="Newton $-H^{-1}g$")
ax.quiver(0, 0, mean_mc[0], mean_mc[1], angles="xy", scale_units="xy", scale=1,
          color="#c53030", alpha=0.8, label="Gibbs mean (MC)")
ax.set_xlim(-0.6, 0.2)
ax.set_ylim(-0.6, 0.2)
ax.set_aspect("equal")
ax.set_title("Quadratic: Gibbs mean equals Newton step")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(alphas, means, "o-", color="#2f855a")
ax.axhline(0, color="k", ls=":")
ax.axhline(-eps_ball, color="k", ls="--", lw=1, label=r"$-\epsilon$")
ax.set_xscale("log")
ax.set_xlabel(r"$\alpha$")
ax.set_ylabel(r"$\Delta\theta^*$")
ax.set_title("Ball constraint: steepest descent at $\\alpha\\to0$, zero at $\\alpha\\to\\infty$")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[2]
ax.loglog(ns, guided_err, "o-", label="guided $q$ at $-\\nabla\\tilde l$")
ax.loglog(ns, plain_err, "s--", label="plain $q$ at 0")
ax.set_xlabel("samples $n$")
ax.set_ylabel("relative error")
ax.set_title("Importance sampling borrows the differentiable surrogate")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_05_06_sampling_optimizer.png", dpi=150, bbox_inches="tight")
print("saved fig_05_06_sampling_optimizer.png")
