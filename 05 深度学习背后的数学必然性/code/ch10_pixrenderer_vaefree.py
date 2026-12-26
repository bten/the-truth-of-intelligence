"""独立教学算例，使用合成参数，不复现论文基准。"""
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['SimHei','Microsoft YaHei','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
k=np.arange(1,17);base=.05+.026*k+.22
for cost in [.04,.12,.22]:
    new=.05+.026*k+cost
    assert np.allclose(base-new,.22-cost)
    ax[0].plot(k,base/new,label=f'新解码 {cost} 秒')
ax[0].set(xlabel='去噪步数',ylabel='原时延 / 新时延',title='串行模型中的解码成本');ax[0].legend()
rng=np.random.default_rng(88);g=rng.normal(size=4000);c=.7*g+rng.normal(size=len(g));u=rng.permutation(c)
encode=lambda x:x[0]+.45*x[1]
cache=encode((g,u))
assert np.array_equal(np.stack([cache]*4),np.stack([encode((g,u)) for _ in range(4)]))
cor=lambda x,y:abs(np.corrcoef(x,y)[0,1])
r=[cor(encode((g,c)),c),cor(cache,u),cor(g,u)]
assert r[1]>.2 and r[2]<.1
ax[1].bar(['原色输入','换色输入','仅几何输入'],r,color=['#364d74','#ca7033','#008575'])
ax[1].set(title='换色后仍可读取颜色',ylabel='与对应颜色的绝对相关系数')
print(r)
plt.tight_layout()
plt.savefig('fig_05_10_pixrenderer_vaefree.png',dpi=150)
plt.close()
