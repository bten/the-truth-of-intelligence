# -*- coding: utf-8 -*-
"""
模型的求解：损失函数、梯度与训练
（苏剑林《更别致的词向量模型(四)：模型的求解》 https://spaces.ac.cn/archives/4675）

simpler glove 的损失为
    L = sum_ij lambda_ij (<vi,vj> - log[ P~(wi,wj)/(P~(wi)P~(wj)) ])^2,
对 vi 的梯度是 4 sum_j lambda_ij r_ij vj（r_ij 为残差）。
脚本做三件事：小规模全批量梯度下降、有限差分梯度校验、Adagrad 的缩放不变性。

运行：python ch03_model_solve.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(4675)
out_dir = os.path.dirname(os.path.abspath(__file__))

WORDS = ["机场", "飞机", "火车", "车站", "乘客", "行李", "车票", "站台", "旅行", "登机"]
V, DIM = len(WORDS), 3

# ---- 小型共现统计：潜在向量给出低秩 PMI 矩阵，叠加少量估计噪声 ----
Z = rng.normal(size=(V, DIM))
Z -= Z.mean(axis=0)
Z *= 1.2
E = rng.normal(size=(V, V))
E = (E + E.T) / 2
M = Z @ Z.T + 0.25 * E          # 低秩信号 + 噪声，最优损失不为零
X = 200.0 * np.exp(0.5 * M)     # 共现频数（仅用于权重）
LAM = (np.minimum(X / 100.0, 1.0)) ** 0.75


def loss_and_grad(W, target, lam):
    R = W @ W.T - target
    loss = float(np.sum(lam * R ** 2))
    grad = 4.0 * ((lam * R) @ W)      # 对称目标，两个方向各计一次
    return loss, grad


# ---- 全批量梯度下降 ----
W = rng.normal(scale=0.3, size=(V, DIM))
W_check = W.copy()
LR = 0.0008
hist = []
checkpoints = {}
for t in range(4001):
    loss, grad = loss_and_grad(W, M, LAM)
    hist.append(loss)
    if t in (0, 100, 500, 1000, 4000):
        checkpoints[t] = loss
    W -= LR * grad

hist = np.array(hist)
print("=== 损失下降 ===")
for t in sorted(checkpoints):
    print("第 %4d 步：loss = %.8f" % (t, checkpoints[t]))
print("loss 显著上升次数 = %d，最终 loss = %.8f"
      % (int(np.sum(np.diff(hist) > 1e-9)), hist[-1]))

# ---- 有限差分梯度校验（在未收敛的点上做） ----
g_ana = loss_and_grad(W_check, M, LAM)[1]
g_num = np.zeros_like(W_check)
h = 1e-6
for i in range(V):
    for k in range(DIM):
        Wp = W_check.copy()
        Wp[i, k] += h
        Wm = W_check.copy()
        Wm[i, k] -= h
        g_num[i, k] = (loss_and_grad(Wp, M, LAM)[0] -
                       loss_and_grad(Wm, M, LAM)[0]) / (2 * h)
rel = np.max(np.abs(g_ana - g_num)) / np.max(np.abs(g_num))
print("\n=== 梯度校验 ===")
print("解析梯度与差分梯度的最大相对误差 = %.3e" % rel)
print("梯度范数 = %.6f" % np.linalg.norm(g_ana))

# ---- Adagrad 的缩放不变性 ----
def adagrad(target, lam, W0, iters=800, lr=0.05):
    Wl = W0.copy()
    acc = np.zeros_like(Wl)
    for _ in range(iters):
        _, g = loss_and_grad(Wl, target, lam)
        acc += g ** 2
        Wl -= lr * g / (np.sqrt(acc) + 1e-8)
    return Wl


W0 = rng.normal(scale=0.3, size=(V, DIM))
Wa = adagrad(M, LAM, W0)
Wb = adagrad(M, 10.0 * LAM, W0)
print("\n=== Adagrad 对 loss 缩放不敏感 ===")
print("loss×1 与 loss×10 得到的词向量最大差 = %.3e"
      % np.max(np.abs(Wa - Wb)))
print("两种解的内积最大差 = %.3e"
      % np.max(np.abs(Wa @ Wa.T - Wb @ Wb.T)))

print("\n=== 参数量 ===")
print("simpler glove：%d 个参数；GloVe：%d 个参数（多出上下文向量与两套偏置）"
      % (V * DIM, 2 * V * DIM + 2 * V))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

ax = axes[0]
ax.plot(hist, color="#4C72B0", lw=1.6)
ax.set_xlabel("迭代步")
ax.set_ylabel("损失")
ax.set_title("全批量梯度下降：损失单调下降")
ax.grid(alpha=0.3)

ax = axes[1]
ax.scatter(g_num.ravel(), g_ana.ravel(), s=22, color="#4C72B0", alpha=0.8)
lim = [g_num.min() * 1.1, g_num.max() * 1.1]
ax.plot(lim, lim, "--", color="#C44E52", lw=1.3, label="y = x")
ax.set_xlabel("有限差分梯度")
ax.set_ylabel("解析梯度")
ax.set_title("梯度校验（相对误差 %.1e）" % rel)
ax.legend()
ax.grid(alpha=0.3)

ax = axes[2]
R = W @ W.T - M
mask = ~np.eye(V, dtype=bool)
ax.hist(R[mask], bins=20, color="#55A868", alpha=0.85)
ax.set_xlabel("残差 $\\langle v_i,v_j\\rangle-\\mathrm{PMI}_{ij}$")
ax.set_ylabel("词对数")
ax.set_title("训练后的残差分布")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_03_model_solve.png"),
            dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_03_model_solve.png")
