"""独立教学算例，使用合成参数，不复现论文基准。"""
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['SimHei','Microsoft YaHei','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
rng=np.random.default_rng(88)
z=rng.normal(size=(128,32));q=rng.normal(size=16)
D,V=rng.normal(size=(2,16,32))/np.sqrt(32)
a=(z@D.T)@q/4;b=z@(D.T@q)/4
assert np.allclose(a,b)
w=np.exp(a-a.max());w/=w.sum()
assert np.allclose(w@(z@V.T),V@(w@z))
scales=np.linspace(0,.5,41);noise=rng.normal(size=z.shape);kl=[]
for scale in scales:
    score=(z+scale*noise)@(D.T@q)/4
    v=np.exp(score-score.max());v/=v.sum();kl.append(w@np.log(w/v))
assert abs(kl[0])<1e-12 and kl[-1]>0
ax[0].plot(scales,kl);ax[0].set(xlabel='共享码扰动标准差',ylabel='KL 散度',title='解码等价仍允许压缩失真')
x=np.linspace(0,.15,41);ratio=147/(2*(1+x))
ax[1].plot(100*x,ratio);ax[1].set(xlabel='附加存储占码长比例（%）',ylabel='容量比',title='额外元数据对压缩比的影响')
print(np.max(abs(a-b)),147/2.12)
plt.tight_layout()
plt.savefig('fig_07_10_2kb_shared_kv.png',dpi=150)
plt.close()
