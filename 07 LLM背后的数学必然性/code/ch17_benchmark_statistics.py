"""17.17 benchmark_statistics 教学验算。来源 https://hamel.dev/blog/posts/benchmarks/"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
colors = ['#166075', '#db753a', '#47a18a']
# 左图为原文连续得分，右图为自设的两个任务
x = np.array([0., 1., .034])
assert round(x.mean(),3) == .345
ax.bar(['Run 1','Run 2','Run 3'], x, color=colors[0])
ax.axhline(x.mean(), color=colors[1], label='Mean 0.345')
ax.legend()
ax.set(title='GDPx: one task', ylabel='Score')
w = np.linspace(0,1,101)
delta = w * .1 - (1-w)*.15
assert np.isclose(delta[60],0) and delta[0]<0<delta[-1]
bx.plot(w,delta,color=colors[0])
bx.axhline(0,color='grey',ls=':')
bx.scatter(.6,0,color=colors[1])
bx.set(title='Two hypothetical tasks', xlabel='Weight on first task',ylabel='A minus B')
print(x.mean(), x.std(ddof=1), w[60])
for panel in (ax, bx):
    panel.spines[['right','top']].set_visible(False)
    panel.grid(axis='y', alpha=.18)
    panel.set_axisbelow(True)
fig.savefig(Path(__file__).with_name("fig_07_17_benchmark_statistics.png"), dpi=150)
