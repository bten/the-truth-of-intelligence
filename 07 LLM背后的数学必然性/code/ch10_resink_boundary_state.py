"""独立教学算例，使用合成参数，不复现论文基准。"""
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['SimHei','Microsoft YaHei','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
rng=np.random.default_rng(88)
q=rng.normal(.4,.6,(6,24,8));k=rng.normal(0,.3,(24,8));b=np.ones(8)*1.8
prefix=-.8*b
# 只替换边界的读出输入，后续位置共用原前缀，隔离边界效应。
def mass(state):
    scores=q@k.T
    scores[:,:,0]+=q@(b+state)
    w=np.exp(scores-scores.max(axis=2,keepdims=True))
    return (w[:,:,0]/w.sum(axis=2)).mean(axis=1)
clean=mass(np.zeros(8));carry=mass(prefix)
reset=mass(prefix*0)
assert np.allclose(clean,reset) and np.all(clean>carry)
ax[0].plot(range(1,7),reset,'o-',label='边界清零（与参考重合）')
ax[0].plot(range(1,7),carry,'s-',label='定向抵消')
ax[0].legend();ax[0].set(title='固定其余打分，只改变边界键',xlabel='模拟层',ylabel='平均注意力权重')
h=np.arange(1,13);u=.3*.6*np.sqrt(8)
for repeated in [True,False]:
    d=0.;vals=[]
    for t in h:
        d=.85*d+u*(repeated or t==1);vals.append(d)
    assert np.allclose(vals,u*((1-.85**h)/.15 if repeated else .85**(h-1)))
    ax[1].plot(h,vals,label='每步注入' if repeated else '单次注入')
ax[1].legend();ax[1].set(title='边界值误差的传播',xlabel='递推步数',ylabel='状态差的范数')
print(clean.mean(),carry.mean(),u*(1-.85**12)/.15)
plt.tight_layout()
plt.savefig('fig_07_10_resink_boundary_state.png',dpi=150)
plt.close()
