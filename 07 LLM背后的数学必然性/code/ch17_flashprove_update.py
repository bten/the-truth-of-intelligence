"""17.14 flashprove_update 教学验算。来源 https://www.anthropic.com/research/progress-on-flashprove"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
colors = ['#166075', '#db753a', '#47a18a']
# 更新表中 1k 请求的每卡吞吐和批量
labels = ['Old', 'Fast', 'Hidden', 'bf16']
rates = np.array([110, 3680, 2900, 852])
batches = [1, 344, 288, 104]
ax.bar(labels, rates, color=colors[0])
for j, b in enumerate(batches):
    ax.text(j, rates[j]+70, f'n={b}', ha='center')
ax.set(ylim=(0,4300), ylabel='Tokens/s per H100', title='1k requests, different batch sizes')
# 仅演示评分定义，截断常数为教学设定
scores = np.array([[3.,2.9], [4.,1.], [2.,2.]])
def difr(y):
    gaps = scores.max(axis=1) - scores[np.arange(3), y]
    return np.minimum(gaps, 1.).sum()
values = [difr(y) for y in ([0,0,0],[1,0,0],[0,1,0])]
assert np.allclose(values, [0,.1,1])
bx.bar(['Top', 'Small gap', 'Clipped'], values, color=colors)
bx.set(title='Illustrative scores, cap = 1', ylabel='DiFR')
print(rates[1]/rates[0], values)
for panel in (ax, bx):
    panel.spines[['right','top']].set_visible(False)
    panel.grid(axis='y', alpha=.18)
    panel.set_axisbelow(True)
fig.savefig(Path(__file__).with_name("fig_07_17_flashprove_update.png"), dpi=150)
