"""独立教学算例，使用合成参数，不复现论文基准。"""
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['SimHei','Microsoft YaHei','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
rho=1+np.sqrt(2)
h=np.array([np.sqrt(2)])
for k in range(1,5):
    h=np.r_[h,1+rho**(k-1),h]
    assert np.isclose(h.sum(),rho**(k+1)-1)
t=np.arange(1,32)
assert np.allclose(h,[1+rho**((int(i)&-int(i)).bit_length()-2) for i in t])
s=np.log2(rho)
assert 51/40>s
ax[0].stem(t,h)
ax[0].set(xlabel='迭代序号',ylabel='归一化步长',title='Silver 表的 31 步递归结构')
T=np.logspace(0,8,100)
ax[1].semilogx(T,T**(s-51/40),color='#00796b')
ax[1].set(xlabel='迭代次数',ylabel='两条幂函数之比',title='假设前置常数相同，仅比较指数')
print(h[:7],s,T[-1]**(s-51/40))
plt.tight_layout()
plt.savefig('fig_03_10_adaptive_silver_rate.png',dpi=150)
plt.close()
