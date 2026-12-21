# -*- coding: utf-8 -*-
"""能量模型 = Langevin 方程的静态解

验证：
1. 最大似然的梯度是 E_p[grad U] - E_q[grad U]；
2. Langevin 离散迭代的静态方差为 sigma^2/(1-eps/(4 sigma^2))；
3. 配分函数的对数导数与 -E_q[grad U] 恒等。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(5)

# p 为真实数据分布 N(0,1)，q 为能量模型 N(mu, sigma^2)
mu, sigma = 0.5, 1.0
N = 400000
xp = rng.normal(0.0, 1.0, size=N)
xq = rng.normal(mu, sigma, size=N)

# grad_mu U = -(x-mu)/sigma^2
g_mu_p = -(xp - mu) / sigma ** 2
g_mu_q = -(xq - mu) / sigma ** 2
g_mu = g_mu_p.mean() - g_mu_q.mean()

# grad_sigma U = -(x-mu)^2/sigma^3
g_s_p = -(xp - mu) ** 2 / sigma ** 3
g_s_q = -(xq - mu) ** 2 / sigma ** 3
g_s = g_s_p.mean() - g_s_q.mean()

print("dL/dmu 蒙特卡洛 =", f"{g_mu:.10f}", " 解析 =", f"{mu/sigma**2:.10f}")
print("dL/dsigma 蒙特卡洛 =", f"{g_s:.10f}", " 解析 =", f"{-(1+mu**2-sigma**2)/sigma**3:.10f}")

# ---------- Langevin 采样 ----------
def langevin(eps, steps=1200, chains=30000):
    x = rng.normal(mu, sigma, size=chains)
    for _ in range(steps):
        x = x - 0.5 * eps * (x - mu) / sigma ** 2 + np.sqrt(eps) * rng.normal(size=chains)
    return x


def tv_distance(samples, mu0, sigma0, bins=120):
    lo, hi = min(samples.min(), mu0 - 5 * sigma0), max(samples.max(), mu0 + 5 * sigma0)
    hist, edges = np.histogram(samples, bins=bins, range=(lo, hi), density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    pdf = np.exp(-0.5 * ((centers - mu0) / sigma0) ** 2) / (sigma0 * np.sqrt(2 * np.pi))
    width = edges[1] - edges[0]
    return 0.5 * np.sum(np.abs(hist * width - pdf * width))


for eps in [0.1, 0.05]:
    samples = langevin(eps)
    var_em = samples.var()
    var_th = sigma ** 2 / (1 - eps / (4 * sigma ** 2))
    tv = tv_distance(samples, mu, sigma)
    print(f"eps={eps:6.3f}: 静态方差 = {var_em:.8f}, 理论 = {var_th:.8f}, "
          f"与 N(mu,sigma^2) 的 TV = {tv:.6f}")
for eps in [0.01, 0.001]:
    var_th = sigma ** 2 / (1 - eps / (4 * sigma ** 2))
    print(f"eps={eps:6.3f}: 理论静态方差 = {var_th:.8f}")

# ---------- 配分函数恒等式 ----------
Z = sigma * np.sqrt(2 * np.pi)
logZ = np.log(Z)
dlogZ = 1.0 / sigma
negEq_grad_s = -(g_s_q.mean())
print("log Z =", f"{logZ:.10f}", " dlogZ/dsigma =", f"{dlogZ:.10f}",
      " -E_q[dU/dsigma] =", f"{negEq_grad_s:.10f}")

# 中心差分核对 dlogZ/dsigma
h = 1e-6
fd_logZ = (np.log((sigma + h) * np.sqrt(2 * np.pi)) -
           np.log((sigma - h) * np.sqrt(2 * np.pi))) / (2 * h)
print("dlogZ/dsigma 中心差分 =", f"{fd_logZ:.10f}")

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

ax = axes[0]
samples = langevin(0.1)
ax.hist(samples, bins=100, density=True, alpha=0.55, label="Langevin eps=0.1")
grid = np.linspace(-4, 5, 400)
ax.plot(grid, np.exp(-0.5 * (grid - mu) ** 2) / np.sqrt(2 * np.pi),
        "k--", lw=2, label="target N(mu,1)")
ax.set_xlabel("x")
ax.set_ylabel("density")
ax.set_title("Langevin stationary distribution")
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1]
epss = np.array([0.1, 0.01, 0.001])
vars_th = sigma ** 2 / (1 - epss / (4 * sigma ** 2))
ax.loglog(epss, vars_th, "o-", label="sigma^2/(1-eps/(4 sigma^2))")
ax.axhline(sigma ** 2, color="k", ls="--", lw=1.5, label="sigma^2")
ax.set_xlabel("step size eps")
ax.set_ylabel("stationary variance")
ax.set_title("discretization inflates the variance")
ax.legend()
ax.grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_10_energy_langevin.png", dpi=150, bbox_inches="tight")
print("saved fig_05_10_energy_langevin.png")
