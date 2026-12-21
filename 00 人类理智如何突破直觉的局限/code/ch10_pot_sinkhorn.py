"""验证 PythonOT/POT 的核心：Sinkhorn 迭代求解熵正则最优传输。

依据 PythonOT/POT 的 sinkhorn 实现：在蒙日-康托洛维奇原问题上加熵正则
    min_{P∈U(a,b)} <P,C> - ε H(P)
其解具有 P = diag(u) K diag(v), K=exp(-C/ε) 的 scaling 形式，
由 Sinkhorn 行列交替缩放求得。ε→0 时收敛到精确 OT 代价。
这对应本书第 10 章"蒙日-康托洛维奇对偶"的可运行实验。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(5)
n = 60
# 一维分布：源 a 集中在左侧，目标 b 集中在右侧（搬运质量）
xs = np.random.randn(n) * 0.6 - 1.5
xt = np.random.randn(n) * 0.6 + 1.5
xs = np.sort(xs)  # 一维二次代价，排序后展示单调配对
xt = np.sort(xt)
a = np.ones(n) / n
b = np.ones(n) / n
C = (xs[:, None] - xt[None, :]) ** 2  # 二次代价


def sinkhorn(C, a, b, eps, n_iter=20000, tol=1e-10):
    # 对数域交替缩放，避免小 eps 时 K 下溢；同时检查行、列边缘误差
    logK = -C / eps
    logu = np.zeros(len(a))
    logv = np.zeros(len(b))
    errs = []
    for _ in range(n_iter):
        logu = np.log(a) - np.logaddexp.reduce(logK + logv[None, :], axis=1)
        logv = np.log(b) - np.logaddexp.reduce(logK + logu[:, None], axis=0)
        P = np.exp(logK + logu[:, None] + logv[None, :])
        err = max(abs(P.sum(axis=1) - a).max(), abs(P.sum(axis=0) - b).max())
        errs.append(err)
        if err < tol:
            break
    return P, np.array(errs)

# Sinkhorn 迭代收敛
eps = 0.05
P, errs = sinkhorn(C, a, b, eps)
cost_sink = (P * C).sum()
print(f"ε={eps}: Sinkhorn 耦合代价 = {cost_sink:.4f}")
print(f"行边际最大误差 = {abs(P.sum(1)-a).max():.2e}, 列边际最大误差 = {abs(P.sum(0)-b).max():.2e}")

# 经验等权一维平方代价：最优耦合按排序配对，精确 W2^2 = mean((x_(i)-y_(i))^2)
# 注意不是 (mean(x)-mean(y))^2；后者仅在某些同方差模型下成立，并非这组有限样本的精确值
exact = np.mean((xs - xt) ** 2)
print(f"经验一维 W2² 精确值（排序配对） = {exact:.4f}")
for e in [0.2, 0.1, 0.05, 0.03, 0.02]:
    Pe, _ = sinkhorn(C, a, b, e)
    print(f"  ε={e:5.3f}: 代价 {(Pe*C).sum():.4f} (与精确差 {abs((Pe*C).sum()-exact):.4f})")

# 一维单调传输图：P 应集中在排序后的配对上（避免交叉=最优）
print(f"排序坐标下主对角线的耦合质量: {np.trace(P)/P.sum():.3f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
im = axes[0].imshow(P, cmap='magma', origin='lower')
axes[0].set_title(f'Sinkhorn 最优耦合矩阵 P (ε={eps})')
axes[0].set_xlabel('目标点 j'); axes[0].set_ylabel('源点 i')
plt.colorbar(im, ax=axes[0], fraction=0.046)

axes[1].semilogy(errs, 'b-', lw=2)
axes[1].set_title('Sinkhorn 行列缩放收敛（边际误差）')
axes[1].set_xlabel('迭代次数'); axes[1].set_ylabel('行边际最大误差')
axes[1].grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('fig_00_10_pot_sinkhorn.png', dpi=150)
plt.show()
