"""5.3.15 golden library：依赖封顶的忠实度分数与三裁判多数表决 教学验算。
来源 https://www.anthropic.com/research/tools-for-a-golden-library"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(12)

# ---------- (a) 依赖 DAG 上的忠实度传播：F(d) = min( raw(d), min_p F(p) ) ----------
n = 60
layers = [0] * 12 + [1] * 18 + [2] * 18 + [3] * 12
raw = 100 * rng.beta(7, 1.5, n)                    # 三个分量（测试通过率、埋错捕获率、读回一致率）的加权平均
parents = [[] for _ in range(n)]
seen = 0
for i, lay in enumerate(layers):
    if lay == 0:
        continue
    cand = [j for j in range(seen) if layers[j] == lay - 1]
    k = rng.integers(1, 4)
    if cand:
        parents[i] = [int(c) for c in rng.choice(cand, size=min(k, len(cand)), replace=False)]
    seen += 1
F = np.zeros(n)
for i in range(n):
    F[i] = raw[i] if not parents[i] else min(raw[i], min(F[p] for p in parents[i]))
print('raw mean %.1f, effective mean %.1f' % (raw.mean(), F.mean()))
print('nodes capped by a dependency: %d / %d' % (int((F < raw - 1e-9).sum()), n))
# 直觉：一个低分依赖会沿 DAG 向下游传导
low = np.argmin(raw)
desc = 0
for i in range(n):
    anc, stack = set(), list(parents[i])
    while stack:
        x = stack.pop()
        if x in anc:
            continue
        anc.add(x)
        stack.extend(parents[x])
    desc += (low in anc)
print('lowest-score node %d (raw %.1f) caps %d descendants' % (low, raw[low], desc))

# ---------- (b) 三盲裁判多数表决：P(多数正确) = p^3 + 3 p^2 (1-p) ----------
p = np.linspace(0.5, 1.0, 101)
maj = p ** 3 + 3 * p ** 2 * (1 - p)
sim = []
for pp in (0.6, 0.7, 0.8, 0.9):
    votes = rng.binomial(3, pp, 200000) >= 2
    sim.append((pp, votes.mean()))
    assert abs(votes.mean() - (pp ** 3 + 3 * pp ** 2 * (1 - pp))) < 0.005
print('majority(0.7)=%.3f, single=0.700' % (0.7 ** 3 + 3 * 0.7 ** 2 * 0.3))

fig, axes = plt.subplots(1, 3, figsize=(12.6, 4), layout='constrained')
ax = axes[0]
bins = np.linspace(20, 100, 22)
ax.hist(raw, bins=bins, alpha=.55, color='#95a5a6', label='raw weighted score')
ax.hist(F, bins=bins, alpha=.65, color='#166075', label='after min-cap over dependencies')
ax.set(xlabel='score (0-100)', ylabel='nodes', title='A weak dependency caps everything below it')
ax.legend(fontsize=8); ax.grid(alpha=.2)

ax = axes[1]
ax.scatter(raw, F, s=18, color='#db753a')
ax.plot([20, 100], [20, 100], 'k--', lw=.8)
ax.set(xlabel='raw score', ylabel='effective fidelity F', title='60-node dependency DAG')
ax.grid(alpha=.2)

ax = axes[2]
ax.plot(p, maj, color='#166075', label='3 referees, majority')
ax.plot(p, p, '--', color='#95a5a6', label='single referee')
ax.scatter([s[0] for s in sim], [s[1] for s in sim], color='#c0392b', zorder=3, label='simulation')
ax.set(xlabel='per-referee accuracy p', ylabel='P(correct verdict)',
       title=r'Majority vote: $p^3+3p^2(1-p)$')
ax.legend(fontsize=8); ax.grid(alpha=.2)

for a in axes:
    a.spines[['right', 'top']].set_visible(False)
fig.savefig(Path(__file__).with_name('fig_08_11_golden_library.png'), dpi=150)
print('saved fig_08_11_golden_library.png')
