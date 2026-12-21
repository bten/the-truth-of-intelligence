# -*- coding: utf-8 -*-
"""
SVD分解（三）：连Word2Vec都只不过是个SVD？
（苏剑林 https://spaces.ac.cn/archives/4233）

词向量层就是 one-hot 全连接层：句子的 one-hot 求和乘上 W 等于词向量求和。
CBOW 是"N 维输入 - n 维隐层 - N 维输出"的三层网络，结构与自编码器/SVD 相同。
脚本验证：词袋求和恒等式、截断 SVD 的最优低秩性、线性自编码器收敛到 SVD 子空间，
以及加上 softmax 非线性后 CBOW 与 SVD 的相似结构还剩多少。

运行：python ch03_svd_word2vec.py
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

rng = np.random.default_rng(4233)
out_dir = os.path.dirname(os.path.abspath(__file__))

TOPICS = [
    ["广州", "深圳", "东莞", "佛山", "珠海", "惠州", "中山", "江门"],
    ["白云山", "广州塔", "珠江", "越秀公园", "陈家祠", "沙面", "长隆", "北京路"],
    ["早茶", "烧鹅", "肠粉", "叉烧", "虾饺", "云吞", "煲仔饭", "双皮奶"],
    ["地铁", "公交", "高铁", "机场", "车站", "码头", "出租车", "单车"],
    ["足球", "篮球", "排球", "乒乓", "羽毛球", "网球", "游泳", "跑步"],
    ["手机", "电脑", "芯片", "软件", "互联网", "人工智能", "算法", "数据"],
]
WORDS = [w for t in TOPICS for w in t]
V = len(WORDS)
IDX = {w: i for i, w in enumerate(WORDS)}
D = 10

C = np.zeros((V, V))
sentences = []
for _ in range(3000):
    t = TOPICS[rng.integers(0, len(TOPICS))]
    s = [t[j] for j in rng.integers(0, len(t), size=rng.integers(5, 9))]
    sentences.append(s)
    ids = [IDX[w] for w in s]
    for a in range(len(ids)):
        for b in range(a + 1, min(a + 4, len(ids))):
            C[ids[a], ids[b]] += 1
            C[ids[b], ids[a]] += 1

total = C.sum()
M = np.log((C * total + 1e-12) / (C.sum(1)[:, None] * C.sum(0)[None, :] + 1e-12))
M = np.maximum(M, 0.0)

U, S, Vt = np.linalg.svd(M, full_matrices=False)
W_svd = U[:, :D] * np.sqrt(S[:D])
C_svd = Vt[:D].T * np.sqrt(S[:D])
X_hat = W_svd @ C_svd.T
rel_rec = np.linalg.norm(M - X_hat) / np.linalg.norm(M)
energy = S[:D].sum() / S.sum()
print("=== 截断 SVD ===")
print("d = %d：相对重构误差 = %.6f，保留能量 = %.6f" % (D, rel_rec, energy))

# ---- 词袋求和恒等式 ----
sent = sentences[0]
ids = [IDX[w] for w in sent]
onehot_sum = np.zeros(V)
np.add.at(onehot_sum, ids, 1.0)
print("\n=== 词袋 = 词向量求和 ===")
print("one-hot 求和乘 W 与直接取词向量求和的最大偏差 = %.3e"
      % np.max(np.abs(onehot_sum @ W_svd - W_svd[ids].sum(0))))

# ---- 线性自编码器 ----
r = np.random.default_rng(1)
Win = r.normal(scale=0.1, size=(V, D))
Wout = r.normal(scale=0.1, size=(D, V))
for it in range(4000):
    R = Win @ Wout - M
    gW = 2 * R @ Wout.T
    gV = 2 * Win.T @ R
    Win -= 0.001 * gW
    Wout -= 0.001 * gV
Uu, _, Vv = np.linalg.svd(Win.T @ W_svd)
Q = Uu @ Vv
proc = np.linalg.norm(Win @ Q - W_svd) / np.linalg.norm(W_svd)
print("线性自编码器 vs SVD：Procrustes 残差 = %.6f" % proc)

# ---- 带 softmax 的 CBOW ----
E = r.normal(scale=0.1, size=(V, D))
for ep in range(400):
    for s in sentences[:600]:
        ii = [IDX[w] for w in s]
        for pos in range(len(ii)):
            ctx = [ii[j] for j in range(len(ii)) if j != pos]
            h = np.mean(E[ctx], axis=0)
            z = E @ h
            p = np.exp(z - z.max())
            p /= p.sum()
            p[ii[pos]] -= 1.0
            g_out = np.outer(p, h)
            g_in = np.zeros_like(E)
            np.add.at(g_in, ctx, (E.T @ p) / len(ctx))
            E -= 0.05 * (g_out + g_in)
print("CBOW 训练完成，词向量范数均值 = %.4f" % np.mean(np.linalg.norm(E, axis=1)))


def pair_cos(W):
    Wn = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)
    G = Wn @ Wn.T
    return G[np.triu_indices(V, 1)]


c_svd, c_cbow = pair_cos(W_svd), pair_cos(E)
corr = np.corrcoef(c_svd, c_cbow)[0, 1]
print("SVD 与 CBOW 的词对余弦相关系数 = %.6f" % corr)

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

ax = axes[0]
ax.bar(range(1, len(S) + 1), S / S.sum(), color="#4C72B0")
ax.axvline(D + 0.5, color="#C44E52", ls="--", lw=1.2, label="截断 d=%d" % D)
ax.set_xlabel("奇异值序号")
ax.set_ylabel("能量占比")
ax.set_title("截断 SVD 保留 %.1f%% 能量" % (100 * energy))
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
ax.scatter(X_hat.ravel(), M.ravel(), s=4, alpha=0.4, color="#55A868")
lim = [0, M.max()]
ax.plot(lim, lim, "--", color="#C44E52", lw=1)
ax.set_xlabel("SVD 重构 $W W^\\top$")
ax.set_ylabel("PPMI 目标")
ax.set_title("低秩分解逼近共现矩阵")
ax.grid(alpha=0.3)

ax = axes[2]
ax.scatter(c_svd, c_cbow, s=8, alpha=0.4, color="#8172B2")
ax.set_xlabel("SVD 词对余弦")
ax.set_ylabel("CBOW 词对余弦")
ax.set_title("softmax 非线性：相关 %.3f" % corr)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_03_svd_word2vec.png"), dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_03_svd_word2vec.png")
