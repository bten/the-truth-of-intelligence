"""图 99-01-01，异或四点的显式特征映射。"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':12,'text.color':'#193450','axes.unicode_minus':False})
fig=plt.figure(figsize=(10,4.6),layout='constrained')
a=fig.add_subplot(121); b=fig.add_subplot(122,projection='3d')
x,y=np.array([[1,1],[-1,-1],[1,-1],[-1,1]]).T
z=x*y
u,v=np.meshgrid([-1.35,1.35],[-1.35,1.35])
b.plot_surface(u,v,u*0,color='#a8c5da',alpha=.44,shade=False)
for s,c,m in [(1,'#007e79','o'),(-1,'#d35720','^')]:
    i=z==s
    a.plot(x[i],y[i],'--',color=c,lw=1.5)
    a.scatter(x[i],y[i],c=c,s=125,marker=m,label='正类' if s==1 else '负类')
    b.scatter(x[i],y[i],z[i],c=c,s=115,marker=m,depthshade=False)
    for j in np.where(i)[0]: b.plot([x[j]]*2,[y[j]]*2,[0,s],':',color=c,lw=2)
a.set(xlim=(-1.4,1.4),ylim=(-1.4,1.4),xticks=[-1,0,1],yticks=[-1,0,1],aspect='equal',xlabel='$x_1$',ylabel='$x_2$',title='输入平面  |  两条同类线段相交')
a.scatter(0,0,c='#193450',s=28); a.legend(loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,-.12))
b.set(xlabel='$x_1$',ylabel='$x_2$',zlabel='$z$',xticks=[-1,0,1],yticks=[-1,0,1],zticks=[-1,0,1],title=r'增加一维  |  $z=x_1x_2$'); b.view_init(19,-63)
base = Path(__file__).resolve().parent
output = base.parent / 'figures' if base.name == 'code' else base
output.mkdir(exist_ok=True)
fig.savefig(output / 'fig_99_01_01.png',dpi=200,bbox_inches='tight')
