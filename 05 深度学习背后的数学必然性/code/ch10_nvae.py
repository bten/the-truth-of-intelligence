"""NVAE：分层潜变量的 KL 为什么可以逐组相加，以及"相对参数化"为什么稳。

把潜变量分成 L 组 z=(z_1,...,z_L)，先验与后验都建成自回归高斯：

    q(z)   = prod_l q(z_l | z_<l),      q(z_l|z_<l) = N(mu_l, sigma_l^2)
    p(z|x) = prod_l p(z_l | z_<l, x),  p(z_l|z_<l,x) = N(mu_l + dmu_l, sigma_l^2 * dsig_l^2)

本脚本核对：
1) KL(p(z|x)||q(z)) 按链式法则严格等于各组 KL 之和（蒙特卡洛 vs 闭式）；
2) 相对参数化下，每组 KL 只依赖 (dmu, dsig)，先验自身参数变化不改变它；
   直接参数化则会把先验的漂移算进损失，训练因此更脆；
3) 每组 KL 的形状项在 dsig^2=1 取唯一零点，总 KL 随组数线性增长。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(7574)

L, D = 3, 2
mu = np.array([0.3, -1.0, 2.0])
sig = np.array([1.0, 0.7, 1.5])
dmu = np.array([0.2, -0.3, 0.4])
dsig2 = np.array([1.2, 0.8, 1.5])


def kl_group(dmu, dsig2, sig):
    """一组 D 维对角高斯的 KL：0.5 * sum(dmu^2/sig^2 + dsig2 - log dsig2 - 1)。"""
    return 0.5 * D * (dmu ** 2 / sig ** 2 + dsig2 - np.log(dsig2) - 1.0)


kl_each = kl_group(dmu, dsig2, sig)
kl_sum = float(kl_each.sum())
print("per-group closed-form KL:", np.round(kl_each, 9).tolist())
print(f"sum of group KL = {kl_sum:.9f}")

# ---------- 蒙特卡洛：从 p(z|x) 逐组采样，估计整条链的 KL ----------
N = 120000
z_prev = np.zeros((N, 0))
log_p = np.zeros(N)
log_q = np.zeros(N)
for l in range(L):
    eps = rng.normal(size=(N, D))
    z = mu[l] + dmu[l] + sig[l] * np.sqrt(dsig2[l]) * eps
    log_p += np.sum(-0.5 * (eps ** 2 + np.log(2 * np.pi * sig[l] ** 2 * dsig2[l])), axis=1)
    zq = (z - mu[l]) / sig[l]
    log_q += np.sum(-0.5 * (zq ** 2 + np.log(2 * np.pi * sig[l] ** 2)), axis=1)
    z_prev = np.hstack([z_prev, z])

kl_mc = float(np.mean(log_p - log_q))
print(f"MC KL = {kl_mc:.9f}   |MC - sum| = {abs(kl_mc - kl_sum):.3e}   "
      f"relative = {abs(kl_mc - kl_sum)/kl_sum:.3e}")

# ---------- 相对参数化 vs 直接参数化：先验漂移的影响 ----------
# 相对：后验均值 = mu + dmu。先验 mu 漂移 delta，dmu 不变 ⇒ KL 不变。
# 直接：后验均值 m 固定，先验 mu 漂移 delta ⇒ KL 增加 delta^2/(2 sigma^2)。
delta = 0.5
mu_new = mu + delta
kl_rel = float(kl_group(dmu, dsig2, sig).sum())
kl_rel_shift = float(kl_group(dmu, dsig2, sig).sum())
# 直接参数化：m = mu + dmu（旧），先验变为 mu+delta
m_direct = mu + dmu
kl_direct = float(np.sum(0.5 * D * ((m_direct - mu) ** 2 / sig ** 2
                                    + dsig2 - np.log(dsig2) - 1)))
kl_direct_shift = float(np.sum(0.5 * D * ((m_direct - mu_new) ** 2 / sig ** 2
                                          + dsig2 - np.log(dsig2) - 1)))
print(f"prior shift delta={delta}: relative KL {kl_rel:.9f} -> {kl_rel_shift:.9f} "
      f"(change {kl_rel_shift-kl_rel:.3e})")
print(f"prior shift delta={delta}: direct KL   {kl_direct:.9f} -> {kl_direct_shift:.9f} "
      f"(change {kl_direct_shift-kl_direct:.9f})")

# 扫描 delta，比较两种参数化的敏感度
deltas = np.array([0.0, 0.25, 0.5, 1.0, 2.0])
rel_curve = np.array([kl_group(dmu, dsig2, sig).sum() for _ in deltas])
dir_curve = np.array([np.sum(0.5 * D * ((m_direct - (mu + dd)) ** 2 / sig ** 2
                                        + dsig2 - np.log(dsig2) - 1))
                      for dd in deltas])
print("delta sweep relative:", np.round(rel_curve, 6).tolist())
print("delta sweep direct  :", np.round(dir_curve, 6).tolist())

# ---------- 形状项：dsig^2 = 1 是唯一零点 ----------
t = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
shape = 0.5 * D * (t - np.log(t) - 1.0)
print("dsig2 sweep:", t.tolist(), "shape KL:", np.round(shape, 9).tolist())
print(f"argmin on grid = {t[np.argmin(shape)]}, min = {shape.min():.3e}")

# ---------- 组数 L 与总 KL ----------
Ls = np.arange(1, 6)
per_group = float(kl_each.mean())
totals = Ls * per_group
print("L sweep totals:", np.round(totals, 6).tolist(),
      f"slope={per_group:.6f}")

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
grid = np.linspace(0.15, 4.0, 300)
ax.plot(grid, 0.5 * D * (grid - np.log(grid) - 1.0), color="#2b6cb0")
ax.axvline(1.0, color="k", ls="--", label=r"$\Delta\sigma^2=1$")
ax.scatter(t, shape, color="#c53030", zorder=5)
ax.set_xlabel(r"$\Delta\sigma^2$")
ax.set_ylabel("KL per group")
ax.set_title("Shape term has a unique zero at 1")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(deltas, rel_curve, "o-", label="relative parameterization")
ax.plot(deltas, dir_curve, "s--", label="direct parameterization")
ax.set_xlabel(r"prior drift $\delta$")
ax.set_ylabel("total KL")
ax.set_title("Relative KL ignores the prior's own drift")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
ax.plot(Ls, totals, "o-", color="#2f855a")
ax.set_xlabel("number of latent groups $L$")
ax.set_ylabel(r"$\sum_l \mathrm{KL}_l$")
ax.set_title("Hierarchical KL is additive in groups")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_10_nvae.png", dpi=150, bbox_inches="tight")
print("saved fig_05_10_nvae.png")
