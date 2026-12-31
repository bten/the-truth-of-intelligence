"""图 99-01-03，同一组观测下的高斯核岭回归。"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':12,'text.color':'#193450','axes.unicode_minus':False})
x=np.arange(-2.,3.); y=np.array([0.,1.,.4,-.8,0.]); t=np.linspace(-3,3,601)
fig,axs=plt.subplots(2,3,figsize=(10,5.4),layout='constrained',height_ratios=[1,1.25])
for (a,b),s in zip(axs.T,[.15,.8,5.]):
    def kernel(u): return np.exp(-.5*((u[:,None]-x)/s)**2)
    G=kernel(x); coef=np.linalg.solve(G+.05*np.eye(5),y)
    assert np.allclose(G@coef+.05*coef,y)
    a.imshow(G,vmin=0,vmax=1,cmap='Blues'); a.set(xticks=[],yticks=[],title=rf'$\sigma={s:g}$')
    b.axhline(0,color='#aabbcc',lw=1); b.plot(t,kernel(t)@coef,c='#007e79',lw=2.5); b.scatter(x,y,c='#d35720',zorder=4,s=40); b.set(xlim=(-3,3),ylim=(-1.15,1.25),xticks=[-2,0,2],xlabel='$t$'); b.spines[['top','right']].set_visible(False)
    print(s, kernel(np.array([.5]))@coef)
axs[0,0].set_ylabel('核矩阵'); axs[1,0].set_ylabel('预测值')
base = Path(__file__).resolve().parent
output = base.parent / 'figures' if base.name == 'code' else base
output.mkdir(exist_ok=True)
fig.savefig(output / 'fig_99_01_03.png',dpi=200,bbox_inches='tight')
