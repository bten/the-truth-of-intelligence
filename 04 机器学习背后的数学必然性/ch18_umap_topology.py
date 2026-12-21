"""
UMAP 流形学习——模糊单纯形集与拓扑保持的必然性

依据仓库：lmcinnes/umap（McInnes et al., 2018）
核心：
  UMAP 基于黎曼几何与单纯形集理论，把高维数据看成流形上的采样，
  目标是低维表示"尽可能保持高维的模糊拓扑结构"。
  步骤：1) 构造高维模糊单纯形集（k 近邻 + 平滑核给出每条边的隶属度）；
        2) 低维表示同样构造模糊单纯形集；
        3) 最小化两者的交叉熵（fuzzy set cross entropy）。
  必然性：高维欧氏距离失效（距离集中），只有局部邻域拓扑稳定——
          所以降维应保持"拓扑"而非"全局距离"。

本脚本用纯 NumPy + 简化版实现：
  1) 高维距离集中现象（距离方差/均值随维度下降）；
  2) 局部模糊单纯形集的构造（隶属度随距离指数衰减，局部连接）；
  3) 梯度下降优化低维嵌入，使交叉熵下降，可视化嵌入保持流形结构（瑞士卷）。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

rng = np.random.default_rng(3)

# ============ 1) 高维距离集中 ============
dims = [2, 5, 10, 50, 100, 500, 1000]
ratios = []
for d in dims:
    P = rng.normal(size=(200, d))
    dists = []
    for i in range(0, 200, 10):
        dd = np.linalg.norm(P[i] - P, axis=1)
        dists.extend(dd[dd > 1e-9])
    dists = np.array(dists)
    ratios.append(dists.std() / dists.mean())
print("高维距离集中：距离标准差/均值 随维度变化")
for d, r in zip(dims, ratios):
    print(f"  d={d:5d} : std/mean = {r:.4f}")

# ============ 2) 构造瑞士卷流形数据（高维嵌入到3D）============
n = 400
t = 1.5 * np.pi * (1 + 2 * rng.random(n))
h = 2 * rng.random(n)
X3 = np.column_stack([t*np.cos(t), h, t*np.sin(t)])
# 加噪升到 10 维，模拟"高维观测但实际在低维流形上"
X = np.column_stack([X3, 0.05*rng.normal(size=(n, 7))])

def pairwise_dists(X):
    d2 = np.sum(X**2, axis=1)[:, None] + np.sum(X**2, axis=1)[None, :] - 2 * X @ X.T
    return np.sqrt(np.maximum(d2, 0))

D = pairwise_dists(X)
np.fill_diagonal(D, np.inf)

# k 近邻模糊单纯形集：隶属度 = exp(-(d_i - rho_i)/sigma_i)
# rho_i = 最近邻距离（局部尺度），sigma_i 由二分搜索定使得隶属度和 ~ log2(k)
k = 10
rho = np.min(D, axis=1)

def smooth_knn_weights(D, rho, k, n_iter=64):
    """UMAP 的平滑 k-NN 权重：二分求 sigma 使 sum exp(-(d-rho)/sigma)=log2(k)。"""
    target = np.log2(k)
    sigma = np.ones(len(D))
    for i in range(len(D)):
        lo, hi = 0.0, 50.0
        for _ in range(n_iter):
            mid = (lo + hi) / 2
            w = np.exp(-np.maximum(D[i] - rho[i], 0) / mid)
            s = w.sum()
            if s > target:
                hi = mid
            else:
                lo = mid
        sigma[i] = (lo + hi) / 2
    return sigma

sigma = smooth_knn_weights(D, rho, k)
W_high = np.exp(-np.maximum(D - rho[:, None], 0) / sigma[:, None])
# 对称化：UMAP 用 fuzzy union: w_ij + w_ji - w_ij*w_ji
W_high = W_high + W_high.T - W_high * W_high.T
np.fill_diagonal(W_high, 0)

# ============ 3) 低维嵌入：最小化模糊集交叉熵 ============
def low_fuzzy_set(Y, a=1.0, b=1.0):
    """低维模糊单纯形集：Cauchy 核隶属度 1/(1+a*d^(2b))。"""
    DY2 = pairwise_dists(Y)**2
    W_low = 1.0 / (1.0 + a * DY2**b)
    np.fill_diagonal(W_low, 0)
    return W_low

def fuzzy_cross_entropy(Y, W_high, a=1.0, b=1.0):
    """UMAP 标准模糊集交叉熵（KL 形式，非负）：
       CE = Σ[ w_h log(w_h/w_l) + (1-w_h) log((1-w_h)/(1-w_l)) ]
    """
    W_low = low_fuzzy_set(Y, a, b)
    eps = 1e-12
    wh = np.clip(W_high, eps, 1-eps)
    wl = np.clip(W_low, eps, 1-eps)
    CE = np.sum(wh * np.log(wh/wl) + (1-wh) * np.log((1-wh)/(1-wl)))
    return CE, W_low

def grad_ce(Y, W_high, a=1.0, b=1.0):
    """交叉熵对低维坐标的梯度（解析推导）。
       dCE/dw_l = -w_h/w_l + (1-w_h)/(1-w_l)
       dw_l/dY = -a*b*d^(2b-2) * 2*(Y_i-Y_j) / denom^2
    """
    diff = Y[:, None, :] - Y[None, :, :]   # (n,n,2)
    DY2 = np.sum(diff**2, axis=2)
    denom = 1.0 + a * DY2**b
    W_low = 1.0 / denom
    np.fill_diagonal(W_low, 0)
    eps = 1e-12
    wh = np.clip(W_high, eps, 1-eps)
    wl = np.clip(W_low, eps, 1-eps)
    dCE_dW = -wh/wl + (1-wh)/(1-wl)         # 注意符号：标准 CE 的梯度
    factor = -a * b * np.maximum(DY2, 1e-12)**(b-1) * 2.0 / denom**2
    # CE 对 Y_i 的梯度含 i 作为行、j 作为列两条对称路径贡献之和，乘 2 与前系数合并
    grad = 2.0 * np.sum((dCE_dW * factor)[:, :, None] * diff, axis=1)
    return grad

# 梯度检验（有限差分验证解析梯度）
Y_test = 0.5 * rng.normal(size=(20, 2))
Wh_test = W_high[:20, :20]
g_analytic = grad_ce(Y_test, Wh_test)
g_numeric = np.zeros_like(Y_test)
eps = 1e-5
for i in range(Y_test.shape[0]):
    for j in range(Y_test.shape[1]):
        Yp, Ym = Y_test.copy(), Y_test.copy()
        Yp[i, j] += eps; Ym[i, j] -= eps
        g_numeric[i, j] = (fuzzy_cross_entropy(Yp, Wh_test)[0] - fuzzy_cross_entropy(Ym, Wh_test)[0]) / (2*eps)
print(f"\n梯度检验：解析 vs 数值 最大相对误差 = {np.max(np.abs(g_analytic-g_numeric))/np.max(np.abs(g_numeric)):.2e}")

# 2D 初始化并梯度下降
Y = 0.5 * rng.normal(size=(n, 2))
lr = 0.15
ce_history = []
for it in range(400):
    ce, _ = fuzzy_cross_entropy(Y, W_high)
    ce_history.append(ce)
    g = grad_ce(Y, W_high)
    g = np.clip(g, -2, 2)
    Y -= lr * g
    lr *= 0.997

ce_final, _ = fuzzy_cross_entropy(Y, W_high)
print(f"交叉熵（KL，非负）：初始 {ce_history[0]:.2f} → 最终 {ce_final:.2f}（下降 {ce_history[0]-ce_final:.2f}）")

# ============ 绘图 ============
fig, axes = plt.subplots(1, 4, figsize=(17, 4))

axes[0].plot(dims, ratios, 'o-', color='tab:blue', lw=2)
axes[0].set_xscale('log'); axes[0].set_xlabel('维度 $d$'); axes[0].set_ylabel('距离 std/mean')
axes[0].set_title('高维距离集中：$d\\uparrow$ 时距离趋同'); axes[0].grid(alpha=0.3)

axes[1].scatter(X3[:, 0], X3[:, 2], c=t, cmap='viridis', s=6)
axes[1].set_title('原始流形（瑞士卷投影）'); axes[1].axis('off')

axes[2].scatter(Y[:, 0], Y[:, 1], c=t, cmap='viridis', s=6)
axes[2].set_title('UMAP 低维嵌入（拓扑保持）'); axes[2].axis('off')

axes[3].plot(ce_history, color='tab:red', lw=1.5)
axes[3].set_xlabel('迭代'); axes[3].set_ylabel('模糊集交叉熵')
axes[3].set_title('优化：交叉熵单调下降'); axes[3].grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_04_18_umap_topology.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"配图已保存：{out}")
