"""独立教学算例，使用合成参数，不复现论文基准。"""
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['SimHei','Microsoft YaHei','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
q=np.linspace(.02,.98,160)
p=.6
var=p*p/q+(1-p)**2/(1-q)-1
assert np.allclose(var,(p-q)**2/(q*(1-q)))
ax[0].plot(q,var)
ax[0].set(title='二元动作的重要性权重方差',xlabel='旧策略动作概率',ylabel='方差（目标概率 0.6）')
x=np.r_[np.zeros(5),np.ones(20),np.zeros(15)]
ax[1].step(range(len(x)),x,where='post',color='0.4',label='输入参数')
for beta in [.1,.5]:
    b=0.;y=[]
    for v in x:
        b+=beta*(v-b)
        y.append(b)
    assert np.isclose(1-y[24],(1-beta)**20)
    ax[1].plot(y,label=f'平均系数 {beta}')
ax[1].legend();ax[1].set(title='参数平均的平滑与滞后',xlabel='更新轮次')
plt.tight_layout()
plt.savefig('fig_06_10_nesterov_policy_opt.png',dpi=150)
plt.close()
