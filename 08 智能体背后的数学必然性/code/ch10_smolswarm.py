"""10.16 smolswarm 教学验算。来源 https://huggingface.co/blog/smolswarm"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
colors = ['#166075', '#db753a', '#47a18a']
# AoPS 对照数据，单位为百分比
labels = ['Base','Solo-SFT','SmolSwarm']
solo = np.array([50.5,54.2,58.0])
team = np.array([69.8,60.6,76.0])
silent = np.array([37.2,79.1,14.8])/100
observed = np.array([11.,57.6,5.3])
expected = 100*silent**4
assert np.allclose(team-solo,[19.3,6.4,18.]) and np.all(observed>expected)
for panel,u,v,title,leg in [(ax,solo,team,'AoPS accuracy (%)',['Solo','Team@4']),
                             (bx,expected,observed,'Silent teams (%)',['Independent model','Observed'])]:
    pos = np.arange(3)
    for j,col in enumerate((u,v)):
        panel.bar(pos+(j-.5)*.38,col,.38,color=colors[j],label=leg[j])
    panel.set(xticks=pos,xticklabels=labels,title=title,ylim=(0,105))
    panel.legend(ncol=2,fontsize=8)
print(team-solo, expected, observed)
for panel in (ax, bx):
    panel.spines[['right','top']].set_visible(False)
    panel.grid(axis='y', alpha=.18)
    panel.set_axisbelow(True)
fig.savefig(Path(__file__).with_name("fig_08_10_smolswarm.png"), dpi=150)
