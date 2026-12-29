"""3.1.8 无嵌入主题发现里的差分隐私分区选择 教学验算（尺度的教学模型）。
来源 https://research.google/blog/embedding-free-topic-discovery-in-google-shopping/"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def dg_pmf(sigma, K):
    """离散高斯 NZ(0, sigma^2) 在整数网格 [-K, K] 上的概率质量（归一化）。"""
    k = np.arange(-K, K + 1)
    w = np.exp(-k * k / (2.0 * sigma * sigma))
    return k, w / w.sum()

def tail_gt(sigma, tau):
    """P(Z > tau)，Z ~ NZ(0, sigma^2)，tau 为整数。"""
    K = int(max(60 * sigma, abs(tau) + 60 * sigma))
    k, p = dg_pmf(sigma, K)
    return float(p[k > tau].sum())

# ---------- 尺度模型 ----------
# 教材高斯机制界：sigma >= Delta*sqrt(2 ln(1.25/delta))/eps；设单关键词频数敏感度 Delta=1。
delta = 1e-5
eps_grid = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0])
sigma_req = np.sqrt(2.0 * np.log(1.25 / delta)) / eps_grid
# 阈值：使空关键词（计数 0）被放行的概率 P(Z > tau) <= delta 的最小整数 tau
taus = []
for s in sigma_req:
    tau = 0
    while tail_gt(s, tau) > delta:
        tau += 1
    taus.append(tau)
taus = np.array(taus)
for s, tau in zip(sigma_req, taus):
    assert tail_gt(s, tau) <= delta and tail_gt(s, tau - 1) > delta
print('eps:', eps_grid.tolist())
print('sigma:', np.round(sigma_req, 2).tolist())
print('tau:', taus.tolist())

# ---------- 优雅降级：重尾关键词频数上，阈值抬高会平滑地少留关键词 ----------
rng = np.random.default_rng(20261229)
n_kw = 600
counts = np.maximum(1, np.floor(rng.lognormal(mean=2.2, sigma=1.2, size=n_kw)).astype(int))
K_s = 80 * 12
keep_kw, keep_mass = [], []
for s, tau in zip(sigma_req, taus):
    k, p = dg_pmf(s, K_s)
    noisy = counts + rng.choice(k, size=n_kw, p=p)
    kept = noisy > tau
    keep_kw.append(kept.mean())
    keep_mass.append(counts[kept].sum() / counts.sum())
keep_kw = np.array(keep_kw)
keep_mass = np.array(keep_mass)
assert keep_kw[-1] > keep_kw[0], (keep_kw[0], keep_kw[-1])
print('retained keywords (eps .25 -> 4):', round(float(keep_kw[0]), 3), '->', round(float(keep_kw[-1]), 3))
print('retained mass     (eps .25 -> 4):', round(float(keep_mass[0]), 3), '->', round(float(keep_mass[-1]), 3))

fig, axes = plt.subplots(1, 3, figsize=(12.5, 4), layout='constrained')
ax = axes[0]
ax.plot(eps_grid, sigma_req, 'o-', color='#166075')
for e, s in zip(eps_grid[::2], sigma_req[::2]):
    ax.annotate(fr'{s:.1f}', (e, s), textcoords='offset points', xytext=(4, 5), fontsize=8)
ax.set(xlabel=r'privacy budget $\varepsilon$', ylabel=r'noise scale $\sigma$',
       title=r'Gaussian-mechanism bound ($\delta=10^{-5}$, $\Delta=1$)')
ax.grid(alpha=.2)

ax = axes[1]
ax.plot(eps_grid, taus, 's-', color='#db753a')
ax.set(xlabel=r'privacy budget $\varepsilon$', ylabel=r'threshold $\tau$',
       title=r'Threshold for $P(Z>\tau)\leq\delta$')
ax.grid(alpha=.2)

ax = axes[2]
ax.plot(eps_grid, keep_kw, 'o-', color='#166075', label='keywords kept')
ax.plot(eps_grid, keep_mass, 's--', color='#47a18a', label='total frequency kept')
ax.set(xlabel=r'privacy budget $\varepsilon$', ylabel='fraction retained',
       title='Graceful degradation (600 keywords)', ylim=(0, 1.02))
ax.legend(fontsize=9)
ax.grid(alpha=.2)

for a in axes:
    a.spines[['right', 'top']].set_visible(False)
fig.savefig(Path(__file__).with_name('fig_01_14_dp_topic_discovery.png'), dpi=150)
print('saved', Path(__file__).with_name('fig_01_14_dp_topic_discovery.png').name)
