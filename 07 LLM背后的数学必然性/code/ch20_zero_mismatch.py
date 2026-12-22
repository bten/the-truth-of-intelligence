"""20.29 zero_mismatch 教学验算。来源 https://vllm.ai/blog/2026-12-18-zero-mismatch-gb200-h200-deepseek-v41"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
colors = ['#166075', '#db753a', '#47a18a']
# 三个 32 元块，每块只有一个非零乘积
blocks = np.zeros((3,32),dtype=np.float32)
blocks[:,0] = [2**24, 1, -(2**24)]
terms = blocks.sum(axis=1,dtype=np.float32)
def reduce_order(order):
    return np.cumsum(terms[order],dtype=np.float32)
a = reduce_order([0,1,2])
b = reduce_order([0,2,1])
assert a[-1] == 0 and b[-1] == 1
assert a.tobytes() == reduce_order([0,1,2]).tobytes()
for line,label in [(a,'Large + small first'),(b,'Cancel first')]:
    ax.plot([1,2,3],line,'o-',label=label)
ax.legend()
ax.set(xticks=[1,2,3],xlabel='Block',ylabel='Partial sum',title='FP32 accumulation order')
bx.bar(['Small first','Cancel first','FP64 reference'],[a[-1],b[-1],terms.sum(dtype=float)],color=colors)
bx.set(ylabel='Final sum',title='Reproducibility and accuracy')
print(a,b)
for panel in (ax, bx):
    panel.spines[['right','top']].set_visible(False)
    panel.grid(axis='y', alpha=.18)
    panel.set_axisbelow(True)
fig.savefig(Path(__file__).with_name("fig_07_20_zero_mismatch.png"), dpi=150)
