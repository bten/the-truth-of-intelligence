"""为什么学习率不宜过小：离散化误差本身就是梯度惩罚。

梯度下降 theta_{t+γ}=theta_t-γ g(theta_t) 精确等价于（保留 γ 一阶项）下面这个
"修正梯度流"的精确解：

    g~(theta) = g(theta) + (γ/4) ∇||g(theta)||^2 = ∇( L + (γ/4)||∇L||^2 )

即有限学习率隐式地给损失加了 (γ/4)||∇L||^2 的梯度惩罚，强度线性正比于 γ。
本脚本核对三件事：
1) 单步位移与修正梯度流的残差是 O(γ^2)，即恒等式在一阶意义下成立；
2) 对二次型，隐式惩罚把每个特征方向的收缩因子改成 1-γλ(1+γλ/2)，尖锐方向被压得更狠；
3) 达到固定精度所需步数按 1/γ 膨胀，而 γ 超过 2/λmax 立刻发散。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(7)


# ---------- 1. 修正梯度的残差是 O(γ^2) ----------
def loss_f(theta):
    # logcosh + 非凸耦合项：L = log cosh(t1) + 0.5 (t2 - t1^2)^2
    return np.log(np.cosh(theta[0])) + 0.5 * (theta[1] - theta[0] ** 2) ** 2


def grad_f(theta):
    t1, t2 = theta
    g1 = np.tanh(t1) - 2.0 * t1 * (t2 - t1 ** 2)
    g2 = t2 - t1 ** 2
    return np.array([g1, g2])


def hess_f(theta):
    t1, t2 = theta
    h11 = 1.0 / np.cosh(t1) ** 2 - 2.0 * (t2 - t1 ** 2) + 8.0 * t1 ** 2
    h12 = -2.0 * t1
    h22 = 1.0
    return np.array([[h11, h12], [h12, h22]])


def modified_grad(theta, gamma):
    g = grad_f(theta)
    h = hess_f(theta)
    return g + 0.5 * gamma * (h @ g)      # (γ/4)∇||g||^2 = (γ/2) H g


def exact_flow(theta0, gamma, substeps=400):
    """用 RK4 细步长积分 theta' = -g~(theta)，从 0 积到 gamma。"""
    theta = theta0.copy()
    dt = gamma / substeps
    for _ in range(substeps):
        k1 = -modified_grad(theta, gamma)
        k2 = -modified_grad(theta + 0.5 * dt * k1, gamma)
        k3 = -modified_grad(theta + 0.5 * dt * k2, gamma)
        k4 = -modified_grad(theta + dt * k3, gamma)
        theta = theta + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return theta


theta0 = np.array([0.6, 0.2])
gammas = [0.005, 0.01, 0.02, 0.05]
res, res_norm = [], []
for gam in gammas:
    euler = theta0 - gam * grad_f(theta0)
    flow = exact_flow(theta0, gam)
    r = np.linalg.norm(euler - flow)
    res.append(r)
    res_norm.append(r / gam ** 2)
    print(f"gamma={gam:5.3f}  |Euler - modified flow| = {r:.3e}   /gamma^2 = {r/gam**2:.4f}")

# 每步"损失下降"与"隐式惩罚增量"的比例恒为 4:1
gam = 0.02
pairs = []
theta = theta0.copy()
for _ in range(60):
    g = grad_f(theta)
    l0 = loss_f(theta)
    theta = theta - gam * g
    pairs.append((l0 - loss_f(theta), 0.25 * gam * g @ g))
pairs = np.array(pairs)
slope = pairs[:, 1] @ pairs[:, 0] / (pairs[:, 0] @ pairs[:, 0])
print(f"per-step: loss decrease = {pairs[:,0].mean():.3e}, "
      f"implicit penalty = {pairs[:,1].mean():.3e}, "
      f"penalty/decrease = {pairs[:,1].sum()/pairs[:,0].sum():.4f}, slope={slope:.4f}")

# ---------- 2. 二次型：隐式惩罚把曲率放大为 λ(1+γλ/2) ----------
lams = np.array([1.0, 10.0])
pool = []
for gam in [0.001, 0.005, 0.02, 0.05]:
    shrink = 1.0 - gam * lams
    shrink_mod = 1.0 - gam * lams * (1.0 + 0.5 * gam * lams)
    pool.append((gam, shrink, shrink_mod))
    print(f"gamma={gam:5.3f}  shrink(GD)={np.round(shrink,4)}  "
          f"shrink(mod)={np.round(shrink_mod,4)}  "
          f"ratio flat/sharp={shrink[0]/shrink[1]:.3f} vs {shrink_mod[0]/shrink_mod[1]:.3f}")

# 步数与 1/γ：二次型上降到 tol 所需步数
tol = 1e-6
curves = {}
for gam in [0.002, 0.01, 0.05]:
    theta = np.ones(2)
    losses = []
    while 0.5 * np.sum(lams * theta ** 2) > tol and len(losses) < 200000:
        theta = theta - gam * lams * theta
        losses.append(0.5 * np.sum(lams * theta ** 2))
    curves[gam] = np.array(losses)
    print(f"gamma={gam:5.3f}  steps to loss<{tol:g}: {len(losses)}   "
          f"steps*gamma={len(losses)*gam:.2f}")

# 稳定性边界：λmax=10 ⇒ γ<0.2
for gam in [0.19, 0.21, 0.3]:
    theta = np.array([1.0, 1.0])
    for _ in range(200):
        theta = theta - gam * lams * theta
    print(f"gamma={gam:.2f}: |theta| after 200 steps = {np.linalg.norm(theta):.3e}")

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
ax.loglog(gammas, res, "o-", label="|Euler - modified flow|")
ax.loglog(gammas, np.array(gammas) ** 2 * res_norm[0], "k--", lw=1,
          label=r"$C\gamma^2$")
ax.set_xlabel(r"$\gamma$")
ax.set_title("Residual of the modified gradient")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
gs = [p[0] for p in pool]
ax.plot(gs, [p[1][0] for p in pool], "o-", label=r"flat dir $\lambda=1$ (GD)")
ax.plot(gs, [p[1][1] for p in pool], "s-", label=r"sharp dir $\lambda=10$ (GD)")
ax.plot(gs, [p[2][1] for p in pool], "k--", lw=1.2,
        label=r"$1-\gamma\lambda(1+\gamma\lambda/2)$")
ax.set_xlabel(r"$\gamma$")
ax.set_ylabel("per-step shrink factor")
ax.set_title("Implicit penalty damps sharp directions harder")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
for gam in curves:
    ax.semilogy(np.arange(len(curves[gam])), curves[gam], label=rf"$\gamma={gam}$")
ax.set_xlabel("step")
ax.set_ylabel("loss")
ax.set_title("Steps to a fixed tolerance scale as $1/\\gamma$")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_05_06_lr_lower_bound.png", dpi=150, bbox_inches="tight")
print("saved fig_05_06_lr_lower_bound.png")
