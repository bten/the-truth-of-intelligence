"""图 99-01-02，两个核截面与一次点求值。"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':12,'text.color':'#193450','axes.unicode_minus':False})
x=np.linspace(-3.7,3.7,601)
a=np.exp(-.5*(x+1)**2); b=np.exp(-.5*(x-1)**2); f=2*a-b
fig,ax=plt.subplots(1,2,figsize=(10,3.8),layout='constrained',sharey=True)
for p in ax:
    p.axhline(0,color='#9fabb5'); p.axvline(0,color='#8292a2',ls=':'); p.spines[['right','top']].set_visible(False); p.set(xlabel='$t$',xticks=[-3,-2,-1,0,1,2,3],ylim=(-1.15,2.3))
ax[0].plot(x,a,color='#007e79',lw=2.6,label='$K(-1,t)$'); ax[0].plot(x,b,color='#d35720',lw=2.6,label='$K(1,t)$');ax[0].legend(frameon=False,ncol=2,loc='upper center'); ax[0].set_title('两个核截面在原点等高')
ax[1].plot(x,f,color='#193e70',lw=2.7); ax[1].set_title('$f(t)=2K(-1,t)-K(1,t)$');
for p in ax:
    p.scatter(0,np.exp(-.5),s=50,color='#ad3870',zorder=5)
    p.annotate('$e^{-1/2}$',(0,np.exp(-.5)),(.65,1.4),arrowprops={'arrowstyle':'->','color':'#ad3870'})
base = Path(__file__).resolve().parent
output = base.parent / 'figures' if base.name == 'code' else base
output.mkdir(exist_ok=True)
fig.savefig(output / 'fig_99_01_02.png',dpi=200,bbox_inches='tight')
