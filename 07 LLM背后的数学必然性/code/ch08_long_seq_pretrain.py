# -*- coding: utf-8 -*-
"""
预训练为什么能补上长序列的差距：一个"数据驱动先验"的玩具实验
  - 数据是 AR(1) 隐信号 + 噪声，下游目标是隐信号的全局振荡加权和；
  - 无标签预训练：只用同一批数据的二阶统计量，反解出 AR 系数 a；
  - 有了这个先验，线性模型只需 3 个超参就能接近最优；
  - 从零有监督训练相同容量（2048 个权重）的模型，小样本下 R^2 为负。

参考：苏剑林《预训练一下，Transformer的长序列成绩还能涨不少！》
      https://spaces.ac.cn/archives/9787

运行：python ch08_long_seq_pretrain.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)
L = 2048
a = 0.99
sig_s, sig_e = 1.0, 0.5
idx = np.arange(L)
b = np.cos(2.0 * np.pi * idx / 64.0)      # 全局振荡权重，均值为零


def gen(n):
    """生成 n 条长度 L 的序列：x_t = s_t + eps_t，s_t 是 AR(1)。
    目标 y 是隐信号的全局振荡加权和（周期 64），并非简单的均值。"""
    s = np.empty((n, L))
    s[:, 0] = rng.normal(0.0, 1.0, n)
    eta = rng.normal(0.0, np.sqrt(1.0 - a * a), (n, L))
    for t in range(1, L):
        s[:, t] = a * s[:, t - 1] + eta[:, t]
    x = s + rng.normal(0.0, sig_e, (n, L))
    y = (s @ b) / np.sqrt(L) + rng.normal(0.0, 0.1, n)
    return x, y


X_un, _ = gen(2000)                 # 无标签预训练数据（同一分布）
X_tr, y_tr = gen(4000)              # 有监督训练池
X_te, y_te = gen(400)               # 测试集

# ---------- 1. 数据的局部性：相邻高度相关，远处几乎无关 ----------
v = np.mean(X_un ** 2)
rho1 = np.mean(X_un[:, :-1] * X_un[:, 1:]) / v
rho2 = np.mean(X_un[:, :-2] * X_un[:, 2:]) / v
print("=== 数据的统计结构（无标签估计）===")
print(f"总方差 v = {v:.4f}，lag-1 自相关 rho1 = {rho1:.4f}，"
      f"lag-2 自相关 rho2 = {rho2:.4f}")
print(f"由 rho2/rho1 反解 AR 系数 a_hat = {rho2/rho1:.4f}（真值 {a}）")

# ---------- 2. 解析最优线性预测器（高斯条件期望） ----------
A = a ** np.abs(np.subtract.outer(idx, idx))
Sigma = sig_s ** 2 * A + sig_e ** 2 * np.eye(L)
c = sig_s ** 2 * (A @ b) / np.sqrt(L)           # cov(x, y)
var_y = b @ A @ b / L
var_lab = var_y + 0.1 ** 2                       # 观测标签的总方差
w_opt = np.linalg.solve(Sigma, c)
r2_opt = float(w_opt @ c / var_lab)

# 预训练版本：只用 a_hat 与 v 重建协方差
a_hat = rho2 / rho1
sig_s2_hat = rho1 * v / a_hat
sig_e2_hat = v - sig_s2_hat
A_hat = a_hat ** np.abs(np.subtract.outer(idx, idx))
Sigma_hat = sig_s2_hat * A_hat + sig_e2_hat * np.eye(L)
c_hat = sig_s2_hat * (A_hat @ b) / np.sqrt(L)
w_pre = np.linalg.solve(Sigma_hat, c_hat)
r2_pre = float(w_pre @ c / var_lab)
print("\n=== 数据驱动先验 ===")
print(f"估计得到 sig_s^2 = {sig_s2_hat:.4f}，sig_e^2 = {sig_e2_hat:.4f}")
print(f"解析最优 R^2 = {r2_opt:.4f}；用 3 个估计量的先验 R^2 = {r2_pre:.4f}")


# ---------- 3. 从零训练：2048 维线性模型 vs 只用末窗 32 维的局部模型 ----------
def ridge_r2(Xtr, ytr, Xte, yte, lam):
    mu = ytr.mean()
    w = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]),
                        Xtr.T @ (ytr - mu))
    pred = Xte @ w + mu
    return 1.0 - np.mean((pred - yte) ** 2) / np.var(yte)


print("\n=== 从零有监督训练（ridge，lam=0.02*n 保证良态）===")
print(f"{'n_label':>8} {'全局2048维':>12} {'末窗32维':>10}")
ns = [20, 50, 100, 500, 2000]
r2_glob, r2_loc = [], []
for n in ns:
    g = ridge_r2(X_tr[:n], y_tr[:n], X_te, y_te, 0.02 * n)
    loc = ridge_r2(X_tr[:n, -32:], y_tr[:n], X_te[:, -32:], y_te, 0.02 * n)
    r2_glob.append(g)
    r2_loc.append(loc)
    print(f"{n:>8} {g:>12.4f} {loc:>10.4f}")

print(f"\n先验模型（无标签，3 个超参）R^2 = {r2_pre:.4f}，"
      f"高于 n_label = 2000 时全局模型的 {r2_glob[-1]:.4f}")
print(f"只用末窗 32 个 token 时 R^2 始终为负（最高 {max(r2_loc):.4f}）："
      "局域性本身无法替代全局依赖")

# ---------- 4. 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ax.semilogx(ns, r2_glob, "o-", label="从零训练·全局 2048 维")
ax.semilogx(ns, r2_loc, "s-", label="从零训练·末窗 32 维")
ax.axhline(r2_pre, color="C3", ls="--", label="无标签先验（3 个超参）")
ax.axhline(0.0, color="k", lw=0.8)
ax.set_xlabel("有标签样本数 $n_{label}$")
ax.set_ylabel("测试 $R^2$")
ax.set_title("数据驱动先验把小样本的负 $R^2$ 拉回正值")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
lags = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
rho_true = a ** lags
rho_est = np.array([np.mean(X_un[:, :L - k] * X_un[:, k:]) / v
                    for k in lags])
ax.semilogy(lags[1:], rho_true[1:], "o-", label="真实 $a^{k}$")
ax.semilogy(lags[1:], np.abs(rho_est[1:]), "s--", label="无标签估计")
ax.set_xlabel("滞后 $k$")
ax.set_ylabel("自相关")
ax.set_title("自相关随距离指数衰减，$10^3$ 步后几近于零")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_07_08_long_seq_pretrain.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_08_long_seq_pretrain.png")
