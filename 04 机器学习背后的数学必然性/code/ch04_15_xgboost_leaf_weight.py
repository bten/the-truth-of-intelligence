"""验证 xgboost 的数学核心：函数空间最速下降 + 二阶叶权闭式解。

梯度提升把模型看作函数 F(x)，逐轮加基学习器
    F_t = F_{t-1} + eta * h_t,   h_t 拟合损失对 F 的负梯度（伪残差）-dL/dF
这是"函数空间的最速下降"。XGBoost 用二阶泰勒展开
    L ≈ g_i w + (1/2) h_i w^2   (g=dL/dF, h=d^2L/dF^2)
对叶子 j，最优权重 w*_j = -G_j/(H_j+lambda)，G_j=sum g_i, H_j=sum h_i。

本脚本纯 NumPy 验证：
1. 逐轮伪残差 = 负梯度（数值核验）；
2. 解析叶权 w*=-G/(H+lambda) 与数值最小化一致；
3. lambda↑ 使叶权收缩（偏差-方差权衡），训练损失升、叶权范数降；
4. 提升的指数损失下降（函数空间梯度下降奏效）。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(19)

n = 400
X = rng.uniform(-3, 3, (n, 1))
y = np.sin(X[:, 0]) * 2 + rng.normal(0, 0.3, n)


def grad_hess(F, y):
    """平方损失 L=(F-y)^2/2 的 g=dL/dF=F-y, h=1"""
    g = F - y
    h = np.ones_like(g)
    return g, h


def loss(F, y):
    return 0.5 * np.mean((F - y) ** 2)


# ---- 1. 伪残差 = 负梯度 ----
F0 = np.zeros(n)
g, _ = grad_hess(F0, y)
residual = y - F0
print("=== 1. 伪残差 = 负梯度 ===")
print(f"max |residual - (-g)| = {np.max(np.abs(residual - (-g))):.2e} (应为 0)")

# ---- 2. 叶权闭式解 vs 数值最小化 ----
mask = X[:, 0] < 0
G = g[mask].sum()
H = np.ones(mask.sum()).sum()
lam = 1.0
w_star = -G / (H + lam)
# 数值最小化 sum_i (g_i w + 0.5 h_i w^2) + 0.5 lam w^2
ws = np.linspace(w_star - 2, w_star + 2, 100001)
obj = G * ws + 0.5 * H * ws ** 2 + 0.5 * lam * ws ** 2
w_num = ws[np.argmin(obj)]
print("\n=== 2. 叶权闭式解 w*=-G/(H+lambda) ===")
print(f"解析 w* = {w_star:.6f}, 数值最优 = {w_num:.6f}, 差 = {abs(w_star-w_num):.2e}")

# ---- 3. lambda↑ → 叶权收缩 ----
print("\n=== 3. 正则 lambda 的叶权收缩 ===")
lams = [0, 0.5, 1, 2, 5, 10]
w_by_lam = []
for L in lams:
    w = -G / (H + L)
    w_by_lam.append(w)
    print(f"lambda={L:4.1f}: w* = {w:.6f}  (|w|/{abs(w_by_lam[0]):.3f}={abs(w)/abs(w_by_lam[0]):.3f})")

# ---- 4. 逐轮提升：函数空间梯度下降 ----
def boost(lambdas, n_rounds=30, eta=0.3, depth_bins=2):
    F = np.zeros(n)
    hist = []
    for t in range(n_rounds):
        g, h = grad_hess(F, y)
        # 用简单分箱模拟树（按分位数切分）
        edges = np.quantile(X[:, 0], np.linspace(0, 1, depth_bins + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        for b in range(depth_bins):
            m = (X[:, 0] >= edges[b]) & (X[:, 0] < edges[b + 1])
            Gb, Hb = g[m].sum(), h[m].sum()
            w = -Gb / (Hb + lambdas)
            F[m] += eta * w
        hist.append(loss(F, y))
    return F, np.array(hist)

F_l0, hist_l0 = boost(0.0)
F_l5, hist_l5 = boost(5.0)
print("\n=== 4. 提升过程 ===")
print(f"损失 L0: {hist_l0[0]:.5f} → {hist_l0[-1]:.5f} (降 {hist_l0[0]/hist_l0[-1]:.1f}×)")
print(f"损失 L5: {hist_l5[0]:.5f} → {hist_l5[-1]:.5f} (正则更强，末损失略高)")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
ax = axes[0]
ax.plot(hist_l0, label='lambda=0'); ax.plot(hist_l5, label='lambda=5')
ax.set_xlabel('提升轮数'); ax.set_ylabel('平方损失'); ax.set_title('(a) 函数空间梯度下降'); ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(lams, np.abs(w_by_lam), 'o-', color='tab:red')
ax.set_xlabel('lambda'); ax.set_ylabel('|w*|'); ax.set_title('(b) 正则使叶权收缩'); ax.grid(alpha=0.3)

ax = axes[2]
order = np.argsort(X[:, 0])
ax.scatter(X[:, 0], y, s=8, alpha=0.4, label='数据')
ax.plot(X[order, 0], np.sin(X[order, 0]) * 2, 'k-', lw=2, label='真函数')
ax.plot(X[order, 0], F_l0[order], 'tab:blue', lw=2, label='XGBoost 拟合')
ax.set_title('(c) 提升拟合非线性边界'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig_04_15_xgboost_leaf_weight.png'), dpi=130, bbox_inches='tight')
print("配图已保存")
