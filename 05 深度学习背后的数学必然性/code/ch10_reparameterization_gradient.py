# -*- coding: utf-8 -*-
"""重参数梯度 vs Score Function 梯度

对 z = mu + sigma * eps, eps~N(0,1)，目标 L(mu)=E[z^2]。
重参数梯度：dL/dmu = E[2z]
SF 梯度：dL/dmu = E[z^2 * (z-mu)/sigma^2]
两者期望相同，但方差不同。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(7)

MU = 0.5
SIGMA = 1.0
N = 400000

eps = rng.normal(size=N)
z = MU + SIGMA * eps

# 路径导数：df/dz * dz/dmu = 2z * 1
grad_reparam = 2.0 * z

# Score function estimator: f(z) * d log p(z)/dmu
grad_sf = (z ** 2) * (z - MU) / SIGMA ** 2

print("重参数梯度均值 =", f"{grad_reparam.mean():.10f}")
print("SF 梯度均值     =", f"{grad_sf.mean():.10f}")
print("解析梯度 2*mu   =", f"{2*MU:.10f}")
print("重参数梯度方差  =", f"{grad_reparam.var():.10f}")
print("SF 梯度方差     =", f"{grad_sf.var():.10f}")
print("方差比 SF/reparam =", f"{grad_sf.var()/grad_reparam.var():.6f}")

# 中心差分核对解析梯度：L(mu)=mu^2+sigma^2
h = 1e-6
fd = ((MU + h) ** 2 + SIGMA ** 2 - ((MU - h) ** 2 + SIGMA ** 2)) / (2 * h)
print("中心差分梯度 =", f"{fd:.10f}")

# 另一种目标 f(z)=(z-1)^2 的方差对比
f2 = (z - 1.0) ** 2
gr2 = 2.0 * (z - 1.0)
gs2 = f2 * (z - MU) / SIGMA ** 2
print("f=(z-1)^2: 重参数方差 =", f"{gr2.var():.10f}", " SF 方差 =", f"{gs2.var():.10f}")

# 作图
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

ax = axes[0]
bins = np.linspace(-8, 12, 120)
ax.hist(grad_reparam, bins=bins, density=True, alpha=0.55, label="reparameterization")
ax.hist(grad_sf, bins=bins, density=True, alpha=0.45, label="score function (REINFORCE)")
ax.axvline(2 * MU, color="k", ls="--", lw=1.5, label="true gradient")
ax.set_xlabel("gradient estimate")
ax.set_ylabel("density")
ax.set_title("same mean, very different variance")
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1]
labels = ["f=z^2", "f=(z-1)^2"]
rep_var = [grad_reparam.var(), gr2.var()]
sf_var = [grad_sf.var(), gs2.var()]
xpos = np.arange(2)
ax.bar(xpos - 0.18, rep_var, width=0.36, label="reparam")
ax.bar(xpos + 0.18, sf_var, width=0.36, label="score function")
ax.set_xticks(xpos)
ax.set_xticklabels(labels)
ax.set_ylabel("gradient variance")
ax.set_title("variance reduction is not a coincidence")
ax.legend()
ax.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_10_reparam_gradient.png", dpi=150, bbox_inches="tight")
print("saved fig_05_10_reparam_gradient.png")
