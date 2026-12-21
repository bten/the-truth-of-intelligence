"""从 MCMC 到模拟退火：细致平衡、对角线补全与温度调度。

1) 标准 MH：接受率 A(y<-x)=min(1, p(y)q(x|y)/(p(x)q(y|x)))。
   未归一化的接受流 q(y|x)A(y|x) 是次随机的，剩余概率全部堆到对角线，
   这样既自动归一化，又保持细致平衡；直接把 q(y|x)p(x) 按行归一化则会破坏平稳分布。
2) 模拟退火：p_tau(x) ∝ exp(f(x)/tau)，tau -> 0 时退化为 one-hot 的全局最大值。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(2021)

# ================= 第一部分：MH 的平稳分布 =================
N = 6
p = np.array([0.05, 0.10, 0.15, 0.25, 0.30, 0.15])
p = p / p.sum()
idx = np.arange(N)
base = np.exp(-0.8 * np.abs(idx[:, None] - idx[None, :]))
drift = 1.0 + 0.35 * (idx[None, :] > idx[:, None])
q = base * drift
q = q / q.sum(axis=1, keepdims=True)          # q[y, x] = q(y <- x)，非对称

# 标准 MH：q[x, y] = q(y <- x) 本身就是行随机矩阵
A_std = np.minimum(1.0, (p[None, :] * q.T) / (p[:, None] * q))
T = q * A_std
np.fill_diagonal(T, 0.0)
T[np.diag_indices(N)] = 1.0 - T.sum(axis=1)
# 未归一化流 q[x,y]*p[x] 直接按行归一化，结果恰好等于 q 本身
T_naive = (q * p[:, None]) / (q * p[:, None]).sum(axis=1, keepdims=True)


def stationary(T):
    vals, vecs = np.linalg.eig(T.T)
    k = np.argmin(np.abs(vals - 1.0))
    v = np.real(vecs[:, k])
    v = np.abs(v)
    return v / v.sum()


pi_mh = stationary(T)
pi_naive = stationary(T_naive)
tv_mh = 0.5 * np.abs(pi_mh - p).sum()
tv_naive = 0.5 * np.abs(pi_naive - p).sum()
db_mh = np.abs(p[:, None] * T - p[None, :] * T.T).max()
db_naive = np.abs(p[:, None] * T_naive - p[None, :] * T_naive.T).max()
print(f"MH: TV(pi,p)={tv_mh:.3e}, 细致平衡最大偏差={db_mh:.3e}, "
      f"行和偏差={np.abs(T.sum(1)-1).max():.3e}")
print(f"直接归一化: TV(pi,p)={tv_naive:.3e}, 细致平衡最大偏差={db_naive:.3e}, "
      f"归一化后转移阵与 q 的最大差={np.abs(T_naive-q).max():.3e}")

# ================= 第二部分：模拟退火 vs 爬山 =================
M = 64
states = np.arange(M)
f = 2.5 * np.exp(-(states - 12) ** 2 / 18.0) + \
    5.0 * np.exp(-(states - 45) ** 2 / 18.0)
best = int(np.argmax(f))
print(f"全局最大值点={best}, f={f[best]:.6f}；局部最大值点=12, f={f[12]:.6f}")


def neighbour(x, rng):
    y = x + rng.choice([-1, 1])
    return int(np.clip(y, 0, M - 1))


def anneal(rng, T=20000, tau0=4.0, tau_end=0.01):
    x = int(rng.integers(0, M))
    traj = [x]
    temps = tau0 * (tau_end / tau0) ** (np.arange(T) / (T - 1))
    hits = []
    for t, tau in enumerate(temps):
        y = neighbour(x, rng)
        a = min(1.0, np.exp((f[y] - f[x]) / tau))
        if rng.random() < a:
            x = y
        traj.append(x)
        if x == best and not hits:
            hits.append(t)
    return x, np.array(traj), (hits[0] if hits else -1)


def hill_climb(rng, T=4000):
    x = int(rng.integers(0, M))
    traj = [x]
    for _ in range(T):
        y = neighbour(x, rng)
        if f[y] >= f[x]:
            x = y
        traj.append(x)
    return x, np.array(traj)


n_runs = 40
sa_success, hc_success, sa_hits = 0, 0, []
for r in range(n_runs):
    x_sa, traj_sa, hit = anneal(np.random.default_rng(1000 + r))
    x_hc, _ = hill_climb(np.random.default_rng(2000 + r))
    sa_success += int(x_sa == best)
    hc_success += int(x_hc == best)
    if hit >= 0:
        sa_hits.append(hit)
print(f"模拟退火成功率={sa_success/n_runs:.4f}, 爬山法成功率={hc_success/n_runs:.4f}")
print(f"退火平均首次命中步数={np.mean(sa_hits):.1f}（总步数 20000）")

# 温度 -> one-hot 的 TV
for tau in [2.0, 0.5, 0.1, 0.02]:
    pt = np.exp(f / tau)
    pt /= pt.sum()
    onehot = np.zeros(M)
    onehot[best] = 1.0
    print(f"tau={tau}: TV(p_tau, one-hot)={0.5*np.abs(pt-onehot).sum():.3e}")
print(f"tau=1, Delta f=-2 时接受率={min(1.0, np.exp(-2.0)):.6f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
ax.plot(states, f, "k-", lw=1.5, label="f(x)")
ax.plot(states[best], f[best], "r*", ms=12, label="global max")
ax.plot(traj_sa[:1200], f[traj_sa[:1200]], ".", ms=3, alpha=0.5, label="SA path")
ax.set_xlabel("state x")
ax.set_ylabel("f(x)")
ax.set_title("Simulated annealing on a bimodal landscape")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.bar([0, 1], [sa_success / n_runs, hc_success / n_runs], color=["tab:red", "tab:blue"])
ax.set_xticks([0, 1])
ax.set_xticklabels(["annealing", "hill climbing"])
ax.set_ylim(0, 1.05)
ax.set_ylabel("success rate")
ax.set_title(f"{n_runs} random starts")
ax.grid(alpha=0.3, axis="y")

ax = axes[2]
ax.plot(pi_mh, "o-", label="MH stationary")
ax.plot(p, "k--", label="target p")
ax.plot(pi_naive, "s-", label="naive normalization")
ax.set_xlabel("state")
ax.set_ylabel("probability")
ax.set_title("Diagonal correction preserves $p$")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig_07_18_mcmc_annealing.png", dpi=150, bbox_inches="tight")
print("saved fig_07_18_mcmc_annealing.png")
