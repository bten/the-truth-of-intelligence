"""8.21 programmatic_inference 教学验算。来源 https://huggingface.co/blog/ibm-research/programmatic-inference"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
colors = ['#166075', '#db753a', '#47a18a']
# 每次调用成本为一，各步骤独立且可以缓存
k = np.arange(1,9)
p = .8
local = k/p
whole = k/p**k
assert np.isclose(local[3],5) and np.isclose(whole[3],9.765625)
ax.plot(k,whole,'o-',label='Restart all')
ax.plot(k,local,'o-',label='Retry failed steps')
ax.set(xlabel='Steps',ylabel='Expected calls',title='Independent checks, p = 0.8')
ax.legend()
rng = np.random.default_rng(77)
x = rng.geometric(p,(100000,4)).sum(1)
y = 4*rng.geometric(p**4,100000)
assert abs(x.mean()-5)<.05 and abs(y.mean()-whole[3])<.15
for data,label in [(y,'Restart all'),(x,'Local repair')]:
    bx.step(np.arange(4,25),[(data<=i).mean() for i in range(4,25)],where='post',label=label)
bx.set(xlabel='Call budget',ylabel='Completion probability',title='Four steps, 100,000 trials')
bx.legend()
print(x.mean(),y.mean())
for panel in (ax, bx):
    panel.spines[['right','top']].set_visible(False)
    panel.grid(axis='y', alpha=.18)
    panel.set_axisbelow(True)
fig.savefig(Path(__file__).with_name("fig_08_08_programmatic_inference.png"), dpi=150)
