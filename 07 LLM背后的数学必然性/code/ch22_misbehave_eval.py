"""8.2.15 agent 越权行为的分类与计数：小样本二项的置信界与检出功效 教学验算。
来源 https://www.langchain.com/blog/how-current-models-misbehave"""
from pathlib import Path
from math import comb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def binom_cdf(k, n, p):
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def cp_upper(k, n, alpha=0.05):
    """Clopper-Pearson 单侧上界：解 P(X<=k; n, p) = alpha/2。"""
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if binom_cdf(k, n, mid) > alpha / 2:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------- (a) 0/n 的 95% 上界 ----------
ns = np.array([8, 10, 12, 16, 20, 24, 30, 32, 48, 64, 100])
ub = np.array([cp_upper(0, int(n)) for n in ns])
for n in (10, 16, 30):
    print('0/%d -> 95%% upper bound %.3f' % (n, cp_upper(0, n)))
print('closed form check 0/16:', round(1 - 0.025 ** (1 / 16), 4))
assert abs(cp_upper(0, 16) - (1 - 0.025 ** (1 / 16))) < 1e-6
n95 = np.log(0.025) / np.log(0.95)
print('n needed for 0/n upper bound <= 5%%: ~%.0f' % n95)

# ---------- (b) 检出功效：真实违规率 p 下，n 次中至少见一次的概率 ----------
p = np.linspace(0, 0.30, 301)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout='constrained')
ax = axes[0]
ax.plot(ns, ub, 'o-', color='#166075')
for n, v in zip(ns[::3], ub[::3]):
    ax.annotate(f'{v:.2f}', (n, v), textcoords='offset points', xytext=(2, 6), fontsize=8)
ax.set(xlabel='samples n (zero violations observed)', ylabel='95% upper bound on rate',
       title='0/n still allows a large rate')
ax.grid(alpha=.2)

ax = axes[1]
for n, c in [(10, '#95a5a6'), (16, '#166075'), (30, '#db753a')]:
    ax.plot(p, 1 - (1 - p) ** n, color=c, label=f'n={n}')
ax.axhline(0.8, ls='--', color='#c0392b', lw=.8)
ax.set(xlabel='true violation rate p', ylabel='P(at least one observed)',
       title='Detection power of a finite sample', xlim=(0, 0.30), ylim=(0, 1.0))
ax.legend(fontsize=9); ax.grid(alpha=.2)

for a in axes:
    a.spines[['right', 'top']].set_visible(False)
fig.savefig(Path(__file__).with_name('fig_07_22_misbehave_eval.png'), dpi=150)
print('saved fig_07_22_misbehave_eval.png')
