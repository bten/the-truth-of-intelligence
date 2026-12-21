# -*- coding: utf-8 -*-
"""
第15章 15.7 配套代码：从 Boosting 到神经网络

一个统一视角：三者都是"在函数空间沿负梯度走一小步"。
  1) AdaBoost：手写决策 stump，指数损失 L(F)=E[exp(-yF)]；
     核验 alpha_m = 0.5*ln((1-eps)/eps) 是精确线搜索解，
     且样本权重 w_i 正比于负梯度 y_i*exp(-y_i*F_i)。
  2) 梯度提升（平方损失）：拟合残差 y-F，核验"残差 = 负梯度"。
  3) 两层 tanh 网络：用参数空间的梯度下降更新 F(x)，
     核验每步的函数增量 df 与函数空间负梯度 -dL/dF 高度同向。

运行：python ch15_boosting_to_nn.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
np.random.seed(0)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------- 数据：圆盘边界，标签 y in {-1,+1} ----------
n = 300
X = np.random.uniform(-1, 1, size=(n, 2))
y = np.where(X[:, 0] ** 2 + X[:, 1] ** 2 < 0.45, 1.0, -1.0)


def best_stump(X, y, w):
    """加权 0-1 误差最小的决策 stump，返回 (eps, h, j, th, polarity)。"""
    best = None
    for j in range(X.shape[1]):
        vals = np.unique(X[:, j])
        ths = (vals[:-1] + vals[1:]) / 2
        if len(ths) > 60:
            ths = np.quantile(ths, np.linspace(0, 1, 60))
        for th in ths:
            left = np.where(X[:, j] <= th, -1.0, 1.0)
            for pol in (1.0, -1.0):
                h = pol * left
                eps = w @ (h != y)
                if best is None or eps < best[0] - 1e-15:
                    best = (eps, h, j, th, pol)
    return best


def best_reg_stump(X, r, candidates=60):
    """平方误差最小的回归 stump：两片叶子各取残差均值。

    返回 (sse, j, th, left_mask, m_left, m_right)。
    """
    best = None
    for j in range(X.shape[1]):
        vals = np.unique(X[:, j])
        ths = (vals[:-1] + vals[1:]) / 2
        if len(ths) > candidates:
            ths = np.quantile(ths, np.linspace(0, 1, candidates))
        for th in ths:
            left = X[:, j] <= th
            if left.sum() == 0 or (~left).sum() == 0:
                continue
            m_l = r[left].mean()
            m_r = r[~left].mean()
            sse = float(np.sum((r[left] - m_l) ** 2) + np.sum((r[~left] - m_r) ** 2))
            if best is None or sse < best[0]:
                best = (sse, j, th, left, m_l, m_r)
    return best


# ================= 1) AdaBoost：指数损失下的前向分步 =================
M = 40
w = np.full(n, 1.0 / n)
F = np.zeros(n)
eps_hist, alpha_hist, Z_hist = [], [], []
err_hist, loss_hist, cos_ada = [], [], []
stump_specs = []
resid_dev = 0.0
alpha_ls_dev = 0.0
norm_dev = 0.0

for m in range(1, M + 1):
    eps, h, j, th, pol = best_stump(X, y, w)
    alpha = 0.5 * np.log((1 - eps) / eps)

    # 指数损失沿 h 方向的精确一维线搜索（对 alpha 求导后二分）
    def dloss(a):
        return np.mean(-y * h * np.exp(-y * (F + a * h)))

    lo, hi = 1e-9, 20.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if dloss(mid) < 0:
            lo = mid
        else:
            hi = mid
    alpha_ls_dev = max(alpha_ls_dev, abs(0.5 * (lo + hi) - alpha))

    # 负梯度 r_i = -dL/dF_i = y_i*exp(-y_i*F_i) 与未归一化权重成正比
    prodZ = 1.0 if m == 1 else float(np.prod(Z_hist))
    resid = y * np.exp(-y * F)
    resid_dev = max(resid_dev, np.max(np.abs(resid - y * n * prodZ * w)) / (n * prodZ))

    # 更新方向 alpha*h 与负梯度的余弦（函数空间里"这一步有多像梯度"）
    u = alpha * h
    denom = np.linalg.norm(u) * np.linalg.norm(resid)
    cos_ada.append(float(u @ resid / denom) if denom > 0 else 0.0)

    w_new = w * np.exp(-alpha * y * h)
    Z = w_new.sum()
    F = F + alpha * h
    w = w_new / Z
    norm_dev = max(norm_dev, abs(w.sum() - 1.0))

    eps_hist.append(eps)
    alpha_hist.append(alpha)
    Z_hist.append(Z)
    err_hist.append(np.mean(np.sign(F) != y))
    loss_hist.append(np.mean(np.exp(-y * F)))
    stump_specs.append((j, th, pol))

eps_hist = np.array(eps_hist)
alpha_hist = np.array(alpha_hist)
err_hist = np.array(err_hist)
loss_hist = np.array(loss_hist)
prodZ = np.cumprod(np.array(Z_hist))
best_m = int(np.argmin(err_hist)) + 1

# ================= 2) 梯度提升（平方损失）：拟合残差 = 负梯度 =================
F_gb = np.zeros(n)
lr_gb = 0.5
mse_gb = []
gb_target_dev = 0.0
for _ in range(120):
    r = y - F_gb                          # 平方损失下 -dL/dF 就是残差
    _, j_s, th_s, left_s, m_l, m_r = best_reg_stump(X, r)
    # 叶子值应等于该叶子内残差（负梯度）的均值
    gb_target_dev = max(gb_target_dev,
                        abs(m_l - r[left_s].mean()), abs(m_r - r[~left_s].mean()))
    step_gb = np.where(left_s, m_l, m_r)
    F_gb = F_gb + lr_gb * step_gb
    mse_gb.append(np.mean((y - F_gb) ** 2))
mse_gb = np.array(mse_gb)

# ================= 3) 两层网络的函数梯度下降 =================
h_dim = 8
rng = np.random.RandomState(1)
W1 = rng.randn(2, h_dim) * np.sqrt(2.0 / 2)
b1 = np.zeros(h_dim)
W2 = rng.randn(h_dim) * np.sqrt(1.0 / h_dim)
b2 = 0.0
eta = 0.05


def forward(X, W1, b1, W2, b2):
    A = np.tanh(X @ W1 + b1)
    return A, A @ W2 + b2


loss_nn, cos_nn, eta_nn, align_nn = [], [], [], []
snapshots = {}
F_prev = forward(X, W1, b1, W2, b2)[1]
for t in range(150):
    A, f = forward(X, W1, b1, W2, b2)
    e = np.exp(-y * f)
    loss_nn.append(float(np.mean(e)))

    # 函数空间负梯度 g_i = -dL/df_i = y_i*exp(-y_i*f_i)/n
    g = y * e / n

    # 参数梯度（链式法则）
    df = -y * e / n                       # dL/df
    dW2 = A.T @ df
    db2 = df.sum()
    dA = np.outer(df, W2) * (1 - A ** 2)
    dW1 = X.T @ dA
    db1 = dA.sum(axis=0)

    W1 -= eta * dW1
    b1 -= eta * db1
    W2 -= eta * dW2
    b2 -= eta * db2

    f_new = forward(X, W1, b1, W2, b2)[1]
    step = f_new - F_prev
    denom = np.linalg.norm(step) * np.linalg.norm(g)
    cos_nn.append(float(step @ g / denom) if denom > 0 else 0.0)
    gg = float(g @ g)
    eta_eff = float(step @ g / gg) if gg > 0 else 0.0
    eta_nn.append(eta_eff)
    # 用单个标量步长解释该步的残差比例
    align_nn.append(float(np.linalg.norm(step - eta_eff * g) / np.linalg.norm(step)))
    if t in (0, 9, 49):
        snapshots[t] = (g.copy(), step.copy(), eta_eff)
    F_prev = f_new

loss_nn = np.array(loss_nn)
cos_nn = np.array(cos_nn)
eta_nn = np.array(eta_nn)
align_nn = np.array(align_nn)

# ================= 数值输出 =================
print("=== AdaBoost：指数损失 / 前向分步 ===")
print(f"第1轮: eps={eps_hist[0]:.6f}  alpha={alpha_hist[0]:.6f}  Z={Z_hist[0]:.6f}")
print(f"第2轮: eps={eps_hist[1]:.6f}  alpha={alpha_hist[1]:.6f}  Z={Z_hist[1]:.6f}")
print(f"训练误差: 第1轮 {err_hist[0]:.4f} -> 第{best_m}轮 {err_hist[best_m - 1]:.4f} -> 第{M}轮 {err_hist[-1]:.4f}")
print(f"指数损失: 第1轮 {loss_hist[0]:.6f} -> 第{best_m}轮 {loss_hist[best_m - 1]:.6e} -> 第{M}轮 {loss_hist[-1]:.6e}")
print(f"prod Z_m 上界: 第{M}轮 {prodZ[-1]:.6e}; 训练误差<prod Z: {bool(err_hist[-1] < prodZ[-1])}")
print(f"|prod Z_m - 平均指数损失| / 平均指数损失 = {abs(prodZ[-1] - loss_hist[-1]) / loss_hist[-1]:.3e}")
print(f"残差(负梯度)与未归一化权重的最大相对偏差 = {resid_dev:.3e}")
print(f"线搜索 alpha* 与 0.5*ln((1-eps)/eps) 的最大偏差 = {alpha_ls_dev:.3e}")
print(f"权重归一化误差最大值 = {norm_dev:.3e}")
print(f"指数损失上升轮数 = {int(np.sum(np.diff(loss_hist) > 0))}")
print(f"AdaBoost 更新方向与负梯度的余弦: 第1轮 {cos_ada[0]:.6f}, "
      f"第10轮 {cos_ada[9]:.6f}, 平均 {np.mean(cos_ada):.6f}, 最小 {np.min(cos_ada):.6f}")

print("\n=== 梯度提升（平方损失，120 轮 stump）===")
print(f"MSE: 初始 {np.mean(y ** 2):.6f} -> 第1轮 {mse_gb[0]:.6f} -> "
      f"第10轮 {mse_gb[9]:.6f} -> 第120轮 {mse_gb[-1]:.6f}")
print(f"R^2: 第1轮 {1 - mse_gb[0] / np.mean(y ** 2):.6f} -> 第120轮 {1 - mse_gb[-1] / np.mean(y ** 2):.6f}")
print(f"叶子值 = 残差均值的最大偏差 = {gb_target_dev:.3e}（残差即负梯度）")

print("\n=== 两层 tanh 网络：参数梯度 = 函数梯度 ===")
print(f"指数损失: 第1步 {loss_nn[0]:.6f} -> 第10步 {loss_nn[9]:.6f} -> 第150步 {loss_nn[-1]:.6e}")
print(f"函数增量 df 与负梯度 -dL/dF 的余弦: 第1步 {cos_nn[0]:.6f}, "
      f"第10步 {cos_nn[9]:.6f}, 平均 {np.mean(cos_nn):.6f}, 最小 {np.min(cos_nn):.6f}")
print(f"最优标量步长的稳定性: eta_eff 范围 [{np.min(eta_nn):.6f}, {np.max(eta_nn):.6f}]，"
      f"给定 eta={eta}")
print(f"单标量步长解释 df 的相对残差: 第1步 {align_nn[0]:.4f}, 平均 {np.mean(align_nn):.4f}")
print(f"AdaBoost 与网络到达接近的损失: AdaBoost {loss_hist[-1]:.6e}, 网络 {loss_nn[-1]:.6e}")

# ================= 配图 =================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

ax = axes[0]
ax.semilogy(np.arange(1, M + 1), loss_hist, "o-", ms=3, label="AdaBoost 指数损失")
ax.semilogy(np.arange(1, 151), loss_nn, "-", lw=1.4, label="两层网络指数损失")
ax.set_xlabel("轮数 / 迭代步")
ax.set_ylabel("平均指数损失（对数轴）")
ax.set_title("同一条损失曲线，两种函数空间走法")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(np.arange(1, 151), cos_nn, "-", lw=1.2, label=r"网络 $\Delta F$ 与 $-\partial L/\partial F$")
ax.plot(np.arange(1, M + 1), cos_ada, "s-", ms=3, label=r"AdaBoost $\alpha_m h_m$ 与残差")
ax.set_xlabel("轮数 / 迭代步")
ax.set_ylabel("余弦相似度")
ax.set_ylim(0, 1.02)
ax.set_title("每一步都近似沿负梯度")
ax.legend(fontsize=8, loc="lower right")
ax.grid(alpha=0.3)

ax = axes[2]
g_s, step_s, eta_s = snapshots[9]
ss_res = float(np.sum((step_s - eta_s * g_s) ** 2))
ss_tot = float(np.sum((step_s - step_s.mean()) ** 2))
r2 = 1 - ss_res / ss_tot
ax.scatter(g_s, step_s, s=12, alpha=0.6, label="第 10 步的实际增量")
ax.plot([g_s.min(), g_s.max()], [eta_s * g_s.min(), eta_s * g_s.max()],
        "r--", lw=1.2, label=rf"$\eta_{{\rm eff}}g$（$R^2={r2:.4f}$）")
ax.set_xlabel(r"函数空间负梯度 $g_i=-\partial L/\partial f_i$")
ax.set_ylabel(r"实际函数增量 $\Delta f_i$")
ax.set_title("一整步参数更新 = 一次函数空间梯度步")
ax.legend(fontsize=8, loc="upper left")
ax.grid(alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(OUT_DIR, "fig_04_15_boosting_to_nn.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
print(f"图片已保存：{fig_path}")
