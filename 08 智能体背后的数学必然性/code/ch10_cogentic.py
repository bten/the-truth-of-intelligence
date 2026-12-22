"""10.15 cogentic 教学验算。来源 https://research.google/blog/mathematical-proof-discovery-with-gemini/"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
colors = ['#166075', '#db753a', '#47a18a']
# 等工作量并行搜索，复核固定串行
m = np.arange(1, 65)
speed = 108 / (100/m + 8)
assert speed[0] == 1 and speed.max() < 13.5
ax.plot(m, speed, color=colors[0])
ax.axhline(13.5, ls='--', color=colors[1])
ax.set(xlabel='Search workers', ylabel='Speedup', title='Fixed work, serial review')
# 独立同分布抽检的命中概率
s = np.arange(1, 5001)
p = .001
hit = -np.expm1(s * np.log1p(-p))
k = np.searchsorted(hit, .95) + 1
assert k == 2995 and hit[k-2] < .95 <= hit[k-1]
bx.plot(s, hit, color=colors[0])
bx.scatter(k, hit[k-1], color=colors[1], label='95% at 2,995')
bx.set(xlabel='Independent tests', ylabel='Detection probability', title='One test hits with probability 0.001')
bx.legend()
print(speed[[0,3,15,63]], k)
for panel in (ax, bx):
    panel.spines[['right','top']].set_visible(False)
    panel.grid(axis='y', alpha=.18)
    panel.set_axisbelow(True)
fig.savefig(Path(__file__).with_name("fig_08_10_cogentic.png"), dpi=150)
