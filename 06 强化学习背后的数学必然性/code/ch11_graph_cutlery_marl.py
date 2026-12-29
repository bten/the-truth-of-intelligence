"""3.3.12 Graph Cutlery 多智能体 RL 的团队奖励与层次化优势 教学验算。
来源 https://huggingface.co/blog/tngtech/multi-agent-rl-teaching-llms-to-coordinate"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# ---------- (a) 团队奖励：R = (E - min(E/2, C)) / E_opt，通信成本封顶为 E/2 ----------
E, E_opt = 8.0, 12.0
C = np.linspace(0, 8, 201)
R_team = (E - np.minimum(E / 2, C)) / E_opt
assert np.isclose(R_team[0], E / E_opt) and np.isclose(R_team[-1], E / (2 * E_opt))
c_half = E / 2

# ---------- (b) 个体奖励 r_i = R_team * 0.2^k：每碰撞一次对数奖励掉 log(5) ----------
k = np.arange(0, 5)
r_k = 0.2 ** k
slope = np.log(0.2)
print('log-loss per collision (nats):', round(float(-slope), 4))
print('r(k) for k=0..4:', np.round(r_k, 5).tolist())

# ---------- (c) 层次化优势恒等式：sum_i A_i = N (rbar_rollout - rbar_group) ----------
rng = np.random.default_rng(7)
N, G = 6, 8
team = rng.uniform(0.15, 0.75, G)
kcol = rng.integers(0, 4, (G, N))
r = team[:, None] * 0.2 ** kcol
A = r - r.mean()
lhs = A.sum(1)
rhs = N * (r.mean(1) - r.mean())
err = float(np.max(np.abs(lhs - rhs)))
total = float(np.abs(A.sum()))
print('max |sum_i A_i - N(rbar_rollout - rbar_group)| =', err)
print('|sum_all A| =', total)
assert err < 1e-12 and total < 1e-12

# 无碰撞项时 rollout 内优势退化为 0，梯度只来自团队项
within = r - r.mean(1, keepdims=True)
print('within-rollout part sums to zero:', float(np.abs(within.sum(1)).max()))

fig, axes = plt.subplots(1, 3, figsize=(12.5, 4), layout='constrained')
ax = axes[0]
ax.plot(C, R_team, color='#166075', lw=2)
ax.axvline(c_half, ls='--', color='#c0392b')
ax.annotate('cap: C = E/2', (c_half, 0.5), textcoords='offset points', xytext=(6, 12), color='#c0392b', fontsize=9)
ax.set(xlabel='communication cost C (eats)', ylabel='team reward',
       title=r'$R=(E-\min(E/2,C))/E_{\mathrm{opt}}$  (E=8, E_opt=12)')
ax.grid(alpha=.2)

ax = axes[1]
ax.plot(k, r_k, 'o-', color='#db753a', label=r'$0.2^{k}$')
ax.plot(k, np.exp(slope * k), 'k:', lw=1, label=r'$e^{-1.609k}$')
ax.set(xlabel='collisions k', ylabel='individual multiplier', title='Collision penalty is binary-like')
ax.legend(fontsize=9)
ax.grid(alpha=.2)

ax = axes[2]
xs = np.arange(G)
ax.bar(xs - 0.2, lhs, width=0.4, color='#166075', label=r'$\sum_i A_i$')
ax.bar(xs + 0.2, rhs, width=0.4, color='#db753a', label=r'$N(\bar r_{roll}-\bar r_{group})$')
ax.set(xlabel='rollout', ylabel='gradient mass', title=f'Hierarchical identity (max err {err:.1e})')
ax.legend(fontsize=9)

for a in axes:
    a.spines[['right', 'top']].set_visible(False)
fig.savefig(Path(__file__).with_name('fig_06_11_graph_cutlery_marl.png'), dpi=150)
print('saved fig_06_11_graph_cutlery_marl.png')
