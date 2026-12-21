# -*- coding: utf-8 -*-
"""
simpler glove：把 PMI 矩阵分解成词向量
（苏剑林《更别致的词向量模型(一)：simpler glove》 https://spaces.ac.cn/archives/4667）

模型假设 PMI(wi,wj) = <vi,vj>，等价于
    P(wi,wj) / (P(wi)P(wj)) = exp(<vi,vj>)。
脚本从一份小型共现计数出发，估计 PMI 矩阵，用梯度下降求解词向量，
并检验：内积是否逼近 PMI；GloVe 的偏置是否让解失去可辨识性。

运行：python ch03_simpler_glove.py
"""

import os
import math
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

rng = np.random.default_rng(4667)
out_dir = os.path.dirname(os.path.abspath(__file__))

WORDS = ["机场", "飞机", "火车", "火车站", "乘客", "行李",
         "车票", "跑道", "站台", "旅行", "延误", "登机"]
V = len(WORDS)

# 潜在语义：真实词向量（3 维），共现概率按 exp(<z_i,z_j>) 倾斜
Z = rng.normal(size=(V, 3)) * 0.9
freq = np.array([8.0, 7.0, 6.5, 6.0, 4.0, 3.5, 3.0, 2.5, 2.5, 2.0, 1.8, 1.6])
p_word = freq / freq.sum()

joint = np.outer(p_word, p_word) * np.exp(Z @ Z.T)
joint = (joint + joint.T) / 2
joint = joint / joint.sum()

# 抽样共现计数（对称计数），再做 +0.5 平滑
N_PAIR = 400000
idx = rng.choice(V * V, size=N_PAIR, p=joint.ravel())
C = np.bincount(idx, minlength=V * V).reshape(V, V).astype(float)
C = C + C.T
C = C + 0.5

Pij = C / C.sum()
Pi = Pij.sum(axis=1)
PMI = np.log(Pij / np.outer(Pi, Pi))
M = (PMI + PMI.T) / 2


def fit_pmi(target, dim=4, iters=8000, lr=0.05, seed=0):
    """min_V sum_ij (<vi,vj> - target_ij)^2，Adam 优化。"""
    r = np.random.default_rng(seed)
    W = r.normal(scale=0.05, size=(V, dim))
    m1 = np.zeros_like(W)
    m2 = np.zeros_like(W)
    b1, b2 = 0.9, 0.999
    hist = []
    for t in range(1, iters + 1):
        G = W @ W.T
        R = G - target
        loss = np.sum(R ** 2)
        hist.append(loss)
        grad = 4.0 * (R @ W)          # 对称目标，两个方向各贡献一次
        m1 = b1 * m1 + (1 - b1) * grad
        m2 = b2 * m2 + (1 - b2) * grad ** 2
        m1h = m1 / (1 - b1 ** t)
        m2h = m2 / (1 - b2 ** t)
        W -= lr * m1h / (np.sqrt(m2h) + 1e-8)
    return W, np.array(hist)


def rmse(A, B):
    return float(np.sqrt(np.mean((A - B) ** 2)))


W, hist = fit_pmi(M)
G = W @ W.T

print("=== 内积逼近 PMI ===")
print("初始 loss = %.6f，最终 loss = %.6f" % (hist[0], hist[-1]))
print("初始 RMSE = %.6f，最终 RMSE = %.6f" % (rmse(np.zeros_like(M), M),
                                            rmse(G, M)))
print("内积与 PMI 的相关系数 = %.6f" % np.corrcoef(G.ravel(), M.ravel())[0, 1])
order = sorted([(M[i, j], i, j) for i in range(V) for j in range(i + 1, V)],
               reverse=True)[:4]
for val, i, j in order:
    print("%s-%s：PMI = %8.4f，内积 = %8.4f"
          % (WORDS[i], WORDS[j], val, G[i, j]))

print("\n=== 可辨识性：正交变换不改变内积 ===")
Q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
G_rot = (W @ Q) @ (W @ Q).T
print("旋转后内积最大偏差 = %.3e" % np.max(np.abs(G_rot - G)))

print("\n=== GloVe 的偏置：平移自由度 ===")


def glove_loss(Wm, bias, target):
    return float(np.sum((Wm @ Wm.T + bias[:, None] + bias[None, :] - target) ** 2))


# 用同样的 W，先取一组最优偏置，再整体平移 c 并相应修正偏置
target = M
c = rng.normal(size=4) * 2.0
# 对给定 W 求最优偏置：b_i + b_j ≈ -(G_ij - M_ij)，用最小二乘
A = np.zeros((V * V, V))
b_vec = np.zeros(V * V)
for i in range(V):
    for j in range(V):
        A[i * V + j, i] += 1
        A[i * V + j, j] += 1
        b_vec[i * V + j] = -(G[i, j] - M[i, j])
b_opt = np.linalg.lstsq(A, b_vec, rcond=None)[0]
loss_no_shift = glove_loss(W, b_opt, target)

Wc = W + c
res1 = Wc @ Wc.T - target
b_vec1 = -res1.ravel()
b_opt1 = np.linalg.lstsq(A, b_vec1, rcond=None)[0]
loss_shift = glove_loss(Wc, b_opt1, target)
print("平移前最优 loss = %.10f，平移后最优 loss = %.10f，差 = %.3e"
      % (loss_no_shift, loss_shift, abs(loss_no_shift - loss_shift)))

def mean_cos(Mx):
    X = Mx / np.linalg.norm(Mx, axis=1, keepdims=True)
    S = X @ X.T
    return float(np.mean(S[np.triu_indices(V, 1)]))


print("平移前平均余弦 = %.6f，平移后平均余弦 = %.6f"
      % (mean_cos(W), mean_cos(Wc)))
print("平移后模长范围 = [%.4f, %.4f]"
      % (np.min(np.linalg.norm(Wc, axis=1)), np.max(np.linalg.norm(Wc, axis=1))))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

ax = axes[0]
mask = ~np.eye(V, dtype=bool)
ax.scatter(M[mask], G[mask], s=28, color="#4C72B0", alpha=0.75, label="词对")
lim = [min(M[mask].min(), G[mask].min()) - 0.3, max(M[mask].max(), G[mask].max()) + 0.3]
ax.plot(lim, lim, "--", color="#C44E52", lw=1.4, label="y = x")
ax.set_xlabel("经验 PMI")
ax.set_ylabel("拟合内积 $\\langle v_i,v_j\\rangle$")
ax.set_title("内积逼近 PMI（相关系数 %.3f）" % np.corrcoef(G.ravel(), M.ravel())[0, 1])
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(hist, color="#4C72B0", lw=1.6)
ax.set_yscale("log")
ax.set_xlabel("迭代步")
ax.set_ylabel("损失（对数轴）")
ax.set_title("全批量梯度下降")
ax.grid(alpha=0.3)

ax = axes[2]
cos_before = []
cos_after = []
X0 = W / np.linalg.norm(W, axis=1, keepdims=True)
X1 = Wc / np.linalg.norm(Wc, axis=1, keepdims=True)
for i in range(V):
    for j in range(i + 1, V):
        cos_before.append(X0[i] @ X0[j])
        cos_after.append(X1[i] @ X1[j])
ax.hist(cos_before, bins=18, alpha=0.65, label="原始解", color="#4C72B0")
ax.hist(cos_after, bins=18, alpha=0.65, label="平移后的解", color="#C44E52")
ax.set_xlabel("词对余弦")
ax.set_ylabel("词对数")
ax.set_title("偏置让平移不可辨识")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_03_simpler_glove.png"),
            dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_03_simpler_glove.png")
