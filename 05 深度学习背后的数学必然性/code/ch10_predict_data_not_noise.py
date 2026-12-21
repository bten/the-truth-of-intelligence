"""
生成扩散模型漫谈（三十一）：预测数据而非噪声
参考：苏剑林《生成扩散模型漫谈（三十一）：预测数据而非噪声》
      https://spaces.ac.cn/archives/11428

要点：
  - 噪声的支撑是全空间（近似各向同性），数据的有效维度往往低得多（低维子流形）。
  - 若模型存在低秩瓶颈（如 32x32x3 -> 768 的线性投影），预测噪声/速度需要
    "满秩恒等映射"，瓶颈会直接截断；预测数据只需拟合低维流形，瓶颈影响小。
  - 实验：在 rank-4 的低维流形数据上，用 rank-r 瓶颈模型分别回归
    x（数据）、eps（噪声）、v（速度），比较可达的最小 MSE。

运行：python ch10_predict_data_not_noise.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

RNG = np.random.default_rng(0)
D, R_TRUE, N = 64, 4, 20000

# 数据位于 rank-4 子空间；噪声铺满整个 64 维空间
A = RNG.normal(size=(D, R_TRUE))
z = RNG.normal(size=(N, R_TRUE))
x1 = z @ A.T                      # 数据
x0 = RNG.normal(size=(N, D))      # 噪声
t = RNG.uniform(0, 1, size=(N, 1))
xt = (1 - t) * x0 + t * x1        # ReFlow 直线插值
v = x1 - x0                       # 速度

targets = {'x (数据)': x1, 'eps (噪声)': x0, 'v (速度)': v}


def reduced_rank_mse(X, Y, r, seeds=None):
    """rank-r PCA 瓶颈 + 最小二乘读出，返回归一化 MSE（除以目标方差）。"""
    Xc = X - X.mean(0)
    cov = Xc.T @ Xc / len(Xc)
    eigval, eigvec = np.linalg.eigh(cov)
    P = eigvec[:, np.argsort(eigval)[::-1][:r]].T   # 主方向
    Z = Xc @ P.T
    Q, *_ = np.linalg.lstsq(Z, Y, rcond=None)
    mse = np.mean((Z @ Q - Y) ** 2)
    return float(mse / Y.var())


ranks = [2, 4, 8, 16, 32, 64]
curves = {k: [] for k in targets}
for r in ranks:
    for k, Y in targets.items():
        curves[k].append(reduced_rank_mse(xt, Y, r))

# 目标本身的有效秩（协方差谱的有效维度，用参与比 (sum s)^2/sum s^2 衡量）
def effective_rank(Y):
    s = np.linalg.svd(Y - Y.mean(0), compute_uv=False)
    return float(s.sum() ** 2 / (s ** 2).sum())


print('=== 目标的有效秩（参与比） ===')
for k, Y in targets.items():
    print(f'  {k:10s}: {effective_rank(Y):.2f}')
print('=== 不同瓶颈秩下的回归 MSE ===')
for i, r in enumerate(ranks):
    print(f'  r={r:2d}: ' + ', '.join(f'{k}={curves[k][i]:.4f}' for k in targets))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for k in targets:
    axes[0].plot(ranks, curves[k], 'o-', label=k)
axes[0].set_xlabel('瓶颈秩 $r$')
axes[0].set_ylabel('回归 MSE')
axes[0].set_title('(a) 低秩瓶颈下只有预测数据容易')
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[0].set_yscale('log')

# 训练集大小对三种目标的影响（固定 r=4）
sizes = [50, 200, 1000, 5000, N]
for k, Y in targets.items():
    vals = []
    for n in sizes:
        vals.append(reduced_rank_mse(xt[:n], Y[:n], 4, seeds=10))
    axes[1].plot(sizes, vals, 'o-', label=k)
axes[1].set_xscale('log')
axes[1].set_yscale('log')
axes[1].set_xlabel('样本数')
axes[1].set_ylabel('回归 MSE (r=4)')
axes[1].set_title('(b) 数据先验让 x-pred 更省样本')
axes[1].legend()
axes[1].grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('fig_05_10_predict_data.png', dpi=150)
plt.close()
print('图片已保存: fig_05_10_predict_data.png')
