# -*- coding: utf-8 -*-
"""Gillespie SSA：连续时间马尔可夫链的精确采样。

基因表达模型（mRNA m，蛋白 n）：
    ∅ -> m        rate 20
    m -> m + n    rate 2.5 m
    m -> ∅        rate 1 m
    n -> ∅        rate 1 n
mRNA 的边缘分布是 Poisson(20)。Gillespie 算法用两个精确事实推进：
等待时间 tau ~ Exp(a0)，反应通道 j 的概率为 a_j/a0。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import factorial

np.random.seed(7)

REACTIONS = [
    (20.0, (0, 0), (1, 0)),
    (2.5,  (1, 0), (1, 1)),
    (1.0,  (1, 0), (0, 0)),
    (1.0,  (0, 1), (0, 0)),
]


def propensity(state):
    m, n = state
    return np.array([
        20.0,
        2.5 * m,
        1.0 * m,
        1.0 * n,
    ])


def simulate(T_total, seed_state=(0, 0)):
    t = 0.0
    state = seed_state
    times = [0.0]
    states = [state]
    taus = []
    a0s = []
    while t < T_total:
        a = propensity(state)
        a0 = a.sum()
        if a0 <= 0:
            break
        tau = -np.log(np.random.random()) / a0
        t += tau
        j = np.searchsorted(np.cumsum(a), np.random.random() * a0)
        dm, dn = REACTIONS[j][1], REACTIONS[j][2]
        state = (state[0] + dn[0] - dm[0], state[1] + dn[1] - dm[1])
        times.append(t)
        states.append(state)
        taus.append(tau)
        a0s.append(a0)
    return np.array(times), np.array(states), np.array(taus), np.array(a0s)


T_BURN = 300.0
T_END = 1800.0
times, states, taus, a0s = simulate(T_END)

grid = np.arange(T_BURN, T_END, 0.05)
idx = np.searchsorted(times, grid, side="right") - 1
m_grid = states[idx, 0]
n_grid = states[idx, 1]

# mRNA 经验分布 vs Poisson(20)
lam = 20.0
maxm = int(m_grid.max())
emp = np.bincount(m_grid, minlength=maxm + 1) / len(m_grid)
pois = np.array([np.exp(-lam) * lam ** k / factorial(k) for k in range(maxm + 1)])
tv_mrna = 0.5 * np.sum(np.abs(emp - pois))
mean_m, var_m = m_grid.mean(), m_grid.var()
mean_n, var_n = n_grid.mean(), n_grid.var()

# 等待时间的精确性：a0 * tau ~ Exp(1)
w = a0s * taus
qs = np.linspace(0.05, 0.95, 19)
ks = np.max(np.abs(np.array([np.mean(w <= q) for q in qs]) - (1 - np.exp(-qs))))
mean_w = w.mean()

# 事件计数与累积倾向函数：N(t) - int a0 dt 是鞅
N_events = len(taus)
compensator = np.sum(a0s * taus)

fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
axes[0].plot(times[times < 600], states[times < 600, 0], lw=0.8, label="mRNA")
axes[0].plot(times[times < 600], states[times < 600, 1], lw=0.8, alpha=0.8, label="protein")
axes[0].set_xlabel("time"); axes[0].set_ylabel("copy number")
axes[0].set_title("SSA trajectory"); axes[0].legend(fontsize=8)

kk = np.arange(maxm + 1)
axes[1].bar(kk, emp, width=0.8, alpha=0.6, label="empirical")
axes[1].plot(kk, pois, "r.-", lw=1.2, label="Poisson(20)")
axes[1].set_xlabel("mRNA count"); axes[1].set_ylabel("probability")
axes[1].set_title("mRNA marginal (TV=%.4f)" % tv_mrna); axes[1].legend(fontsize=8)

axes[2].hist(w, bins=60, density=True, alpha=0.6, label=r"$a_0\tau$")
qq = np.linspace(0, 6, 200)
axes[2].plot(qq, np.exp(-qq), "r-", lw=1.5, label="Exp(1)")
axes[2].set_xlabel(r"$a_0\tau$"); axes[2].set_ylabel("density")
axes[2].set_title("waiting time exactness"); axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig_01_10_gillespie.png", dpi=150, bbox_inches="tight")
plt.close()

print("events =", N_events, " grid samples =", len(grid))
print("mRNA mean = %.6f, var = %.6f (theory 20/20)" % (mean_m, var_m))
print("mRNA TV to Poisson(20) = %.6f" % tv_mrna)
print("protein mean = %.6f, var = %.6f, Fano = %.6f" % (mean_n, var_n, var_n / mean_n))
print("a0*tau: mean = %.6f, max CDF deviation = %.6f" % (mean_w, ks))
print("N_events = %d, integrated propensity = %.3f, relative gap = %.6f"
      % (N_events, compensator, abs(N_events - compensator) / compensator))
