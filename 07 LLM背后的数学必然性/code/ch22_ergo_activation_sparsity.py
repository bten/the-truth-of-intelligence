"""9.7.8 ReLU² 激活稀疏：行跳过的并集规则与带宽 roofline 教学验算。
来源 https://vllm.ai/blog/2026-12-22-ergo-activation-sparsity"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(11)

# ---------- (a) 精确的并集规则：可跳过行 = 所有路由 token 都为 0 的通道 ----------
d = 4096
m = 4
active = rng.random((m, d)) < 0.10                     # True = 该 token 的通道非零
union = active.any(0)
from functools import reduce
assert int(union.sum()) == reduce(np.union1d, [np.where(a)[0] for a in active]).size
print('m=%d, per-token zero=%.1f%%, skippable rows=%.1f%%'
      % (m, 100 * (1 - active.mean()), 100 * (1 - union.mean())))

# ---------- (b) iid 近似：每行可跳过概率 z^m；M ~ Binomial(B, 8/256) ----------
q = 8.0 / 256.0
B = np.array([1, 2, 4, 8, 16, 32, 64, 128])
print('B   tokens/expert  skip(z=.85)  skip(z=.90)  skip(z=.95)')
for b in B:
    print('%4d %8.2f      %6.3f       %6.3f       %6.3f'
          % (b, b * q, (1 - q * .15) ** b, (1 - q * .10) ** b, (1 - q * .05) ** b))

# ---------- (c) 带宽 roofline 示意：H200 级别参数，4-bit 权重 ----------
BW = 4.8e12         # bytes/s
PEAK = 989e12       # FLOP/s (BF16 dense)
d_model, d_int = 4096, 2048
bytes_dense = d_model * d_int * 0.5                 # 4-bit = 0.5 byte/param
mem_time = bytes_dense / BW
m_grid = np.logspace(-1, 2.0, 200)
comp_time = 2 * m_grid * d_model * d_int / PEAK
z = 0.90
s = 1 - z ** m_grid                                 # 需要保留的行比例
t_dense = np.maximum(mem_time, comp_time)
t_sparse = np.maximum(s * mem_time, comp_time)
speedup = t_dense / t_sparse
ideal = 1.0 / s
cross = m_grid[np.argmax(speedup < 1.02)]
print('ideal roofline crossover m ~', round(float(cross), 1), '(tokens per expert per step)')
print('at m=0.5 ideal speedup %.1fx; at m=4 %.1fx' % (
    float(ideal[np.argmin(abs(m_grid - 0.5))]), float(ideal[np.argmin(abs(m_grid - 4))])))

# ---------- 图 ----------
fig, axes = plt.subplots(1, 3, figsize=(12.8, 4), layout='constrained')
ax = axes[0]
ms = np.linspace(0, 8, 161)
for zz, c in [(0.84, '#95a5a6'), (0.90, '#166075'), (0.97, '#47a18a')]:
    ax.plot(ms, zz ** ms, color=c, label=fr'$z={zz:.2f}$')
ax.axhspan(0.76, 0.97, xmin=0.0, xmax=0.08, color='#db753a', alpha=.35)
ax.annotate('reported B=16:\n76-97% rows skipped', (0.55, 0.985), xytext=(1.4, 0.86), fontsize=8,
            arrowprops=dict(arrowstyle='->', lw=.7))
ax.plot([4], [0.59], 'o', color='#c0392b')
ax.annotate('B=128, layer 32: 59%', (4, 0.59), textcoords='offset points', xytext=(8, -14),
            fontsize=8, color='#c0392b')
ax.set(xlabel='tokens reaching the same expert m', ylabel='fraction of rows skippable',
       title=r'Union rule under iid approximation: $z^m$', ylim=(0, 1.02))
ax.legend(fontsize=8); ax.grid(alpha=.2)

ax = axes[1]
ax.loglog(m_grid, ideal, '--', color='#95a5a6', label='ideal 1/s(m)')
ax.loglog(m_grid, speedup, color='#166075', label='roofline speedup')
ax.axhline(1.0, color='k', lw=.6)
ax.axvline(cross, ls=':', color='#c0392b')
ax.annotate(f'm*~{cross:.0f}', (cross, 1.0), textcoords='offset points', xytext=(4, 8), fontsize=8, color='#c0392b')
ax.axvline(2.0, ls='-.', color='#db753a')
ax.annotate('measured cutoff\nB=64 (m=2)', (2.0, 2.0), textcoords='offset points', xytext=(4, 4), fontsize=8, color='#db753a')
ax.set(xlabel='tokens per expert m', ylabel='speedup vs dense',
       title='Bandwidth roofline, 4-bit down-projection')
ax.legend(fontsize=8); ax.grid(alpha=.2, which='both')

ax = axes[2]
labels = ['4-bit rows', '8-bit rows']
mb = [45, 82]; us = [25.0, 18.7]
xx = np.arange(2)
b1 = ax.bar(xx - 0.18, mb, width=0.36, color='#166075', label='bytes read (MB)')
b2 = ax.bar(xx + 0.18, us, width=0.36, color='#db753a', label='time (us)')
for bar, v in zip(b1, mb):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f'{v}', ha='center', fontsize=8)
for bar, v in zip(b2, us):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f'{v:.1f}', ha='center', fontsize=8)
ax.set_xticks(xx); ax.set_xticklabels(labels)
ax.set(ylabel='value', title='B300 batch 16: fewer bytes is not faster')
ax.legend(fontsize=8)

for a in axes:
    a.spines[['right', 'top']].set_visible(False)
fig.savefig(Path(__file__).with_name('fig_07_22_ergo_sparsity.png'), dpi=150)
print('saved fig_07_22_ergo_sparsity.png')
