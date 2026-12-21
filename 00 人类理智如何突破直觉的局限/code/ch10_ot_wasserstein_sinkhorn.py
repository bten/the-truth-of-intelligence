import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(2026)
n_samples = 50

# 生成源分布：高斯分布
source = np.random.normal(loc=(-2, 0), scale=0.8, size=(n_samples, 2))
# 生成目标分布：两个高斯分布混合
target = np.vstack([
    np.random.normal(loc=(2, -1.5), scale=0.6, size=(n_samples//2, 2)),
    np.random.normal(loc=(2, 1.5), scale=0.6, size=(n_samples//2, 2))
])

# 均匀经验分布，采用对数域迭代以避免小核值下溢
def sinkhorn(C, reg=0.15, max_iter=20000):
    n, m = C.shape
    if reg <= 0 or not np.isfinite(C).all():
        raise ValueError('请检查成本与正则强度')
    logK = -C / reg
    v = np.zeros(m)
    for i in range(max_iter):
        u = -np.log(n) - np.logaddexp.reduce(logK + v, axis=1)
        v = -np.log(m) - np.logaddexp.reduce(logK + u[:, None], axis=0)
        if i % 10 == 0:
            P = np.exp(logK + u[:, None] + v)
            if max(abs(P.sum(1)-1/n).max(), abs(P.sum(0)-1/m).max()) < 1e-10:
                return P
    raise RuntimeError('边缘误差未达标')

C = ((source[:, None, :] - target[None, :, :])**2).sum(axis=2)
P = sinkhorn(C)
rms = np.sqrt(np.sum(P * C))
print(f'总质量 {P.sum():.8f}，正则化方案的均方根运输距离 {rms:.5f}')
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(*source.T, color='#116a90', label='源分布', zorder=3)
ax.scatter(*target.T, color='#bb5237', label='目标分布', zorder=3)
for i, j in zip(*np.where(P > 0.001)):
    ax.plot(*np.vstack([source[i], target[j]]).T, color='#647788', alpha=min(P[i,j]*45,0.8))
ax.set_title(f'熵正则化传输方案   |   均方根运输距离 {rms:.3f}')
ax.set_aspect('equal', adjustable='datalim')
ax.legend()
plt.tight_layout()
plt.savefig('fig_00_10_01.png', dpi=150)
plt.show()