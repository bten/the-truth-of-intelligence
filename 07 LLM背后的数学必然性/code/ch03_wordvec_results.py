# -*- coding: utf-8 -*-
"""
有趣的结果：模长即重要性、类比与句向量
（苏剑林《更别致的词向量模型(五)：有趣的结果》 https://spaces.ac.cn/archives/4677）

若 PMI(w,w) = ||v_w||^2 且 P(w,w) ~ P(w)，就有 ||v_w||^2 ~ -log P(w)。
脚本从一个含对角项的低秩 PMI 矩阵求解词向量，检验模长与频率的关系、
类比向量的最近邻，以及"词向量求和"作为句向量的代数依据。

运行：python ch03_wordvec_results.py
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

rng = np.random.default_rng(4677)
out_dir = os.path.dirname(os.path.abspath(__file__))

WORDS = ["的", "了", "是", "在", "和", "我", "机场", "火车站",
         "飞机", "火车", "乘客", "行李", "跑道", "登机"]
V, DIM = len(WORDS), 6
IDX = {w: i for i, w in enumerate(WORDS)}

p_word = np.array([0.180, 0.120, 0.100, 0.080, 0.070, 0.060,
                   0.012, 0.010, 0.009, 0.008, 0.006, 0.005, 0.004, 0.003])
p_word = p_word / p_word.sum()
target_norm2 = -np.log(p_word)

# 构造潜在方向：机场 = 场所 + 航空，火车站 = 场所 + 铁路，类比近似成立
Q, _ = np.linalg.qr(rng.normal(size=(DIM, DIM)))
e = Q.T                                   # e[0..5] 为 6 维正交基


def unit(x):
    return x / np.linalg.norm(x)


U = rng.normal(size=(V, DIM))
U /= np.linalg.norm(U, axis=1, keepdims=True)
U[IDX["机场"]] = unit(e[0] + 1.0 * e[1] + 0.05 * rng.normal(size=DIM))
U[IDX["飞机"]] = unit(e[1] + 0.05 * rng.normal(size=DIM))
U[IDX["火车"]] = unit(e[2] + 0.05 * rng.normal(size=DIM))
U[IDX["火车站"]] = unit(e[0] + 0.95 * e[2] + 0.05 * rng.normal(size=DIM))
U[IDX["跑道"]] = unit(e[1] + 0.5 * e[3] + 0.05 * rng.normal(size=DIM))
U[IDX["登机"]] = unit(e[1] + 0.4 * e[3] + 0.05 * rng.normal(size=DIM))

TRUE = U * np.sqrt(target_norm2)[:, None]     # ||v_w||^2 = -log P(w)
PMI = TRUE @ TRUE.T + 0.02 * (lambda E: (E + E.T) / 2)(rng.normal(size=(V, V)))


def fit_pmi(target, iters=12000, lr=0.05, seed=1):
    r = np.random.default_rng(seed)
    W = r.normal(scale=0.1, size=(V, DIM))
    m1 = np.zeros_like(W)
    m2 = np.zeros_like(W)
    b1, b2 = 0.9, 0.999
    for t in range(1, iters + 1):
        R = W @ W.T - target
        grad = 4.0 * (R @ W)
        m1 = b1 * m1 + (1 - b1) * grad
        m2 = b2 * m2 + (1 - b2) * grad ** 2
        W -= lr * (m1 / (1 - b1 ** t)) / (np.sqrt(m2 / (1 - b2 ** t)) + 1e-8)
    return W


W = fit_pmi(PMI)
G = W @ W.T
norm2 = np.sum(W ** 2, axis=1)

print("=== 模长与频率 ===")
slope, intercept = np.polyfit(target_norm2, norm2, 1)
corr = np.corrcoef(target_norm2, norm2)[0, 1]
ss_res = np.sum((norm2 - (slope * target_norm2 + intercept)) ** 2)
ss_tot = np.sum((norm2 - norm2.mean()) ** 2)
print("拟合 PMI 的 RMSE = %.6f" % np.sqrt(np.mean((G - PMI) ** 2)))
print("||v||^2 对 -log P(w) 回归：斜率 = %.6f，截距 = %.6f，R^2 = %.6f"
      % (slope, intercept, 1 - ss_res / ss_tot))
for w in ["的", "了", "是", "机场", "火车站", "跑道"]:
    k = IDX[w]
    print("%-3s：P = %.5f，-log P = %.4f，||v||^2 = %.4f，||v|| = %.4f"
          % (w, p_word[k], target_norm2[k], norm2[k], np.sqrt(norm2[k])))

print("\n=== 类比 ===")
combo = W[IDX["机场"]] - W[IDX["飞机"]] + W[IDX["火车"]]
sims = np.array([combo @ W[k] / (np.linalg.norm(combo) * np.linalg.norm(W[k]))
                 for k in range(V)])
order = np.argsort(-sims)
for k in order[:3]:
    print("%s：cos = %.6f" % (WORDS[k], sims[k]))

print("\n=== 句向量 ===")
sent_a = ["机场", "乘客", "行李", "登机"]
sent_b = ["行李", "登机", "机场", "乘客"]
sent_c = ["火车", "行李", "火车", "行李"]


def sent_vec(ws):
    return np.sum([W[IDX[w]] for w in ws], axis=0)


va, vb, vc = sent_vec(sent_a), sent_vec(sent_b), sent_vec(sent_c)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


print("同词不同序句子的 cos = %.6f" % cos(va, vb))
print("无关句子的 cos = %.6f" % cos(va, vc))

# 关键词打分：<sum_i v_i, v_w> 与 prod_i PMI 的排序完全一致
w = IDX["登机"]
score_vec = va @ W[w]
score_prod = np.sum([W[IDX[t]] @ W[w] for t in sent_a])
print("句向量打分与逐项 PMI 求和的差 = %.3e" % abs(score_vec - score_prod))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

ax = axes[0]
ax.scatter(target_norm2, norm2, s=45, color="#4C72B0")
xx = np.linspace(target_norm2.min() - 0.2, target_norm2.max() + 0.2, 10)
ax.plot(xx, slope * xx + intercept, "--", color="#C44E52", lw=1.3,
        label="斜率 %.3f，$R^2$=%.3f" % (slope, 1 - ss_res / ss_tot))
for w in ["的", "机场", "火车站"]:
    k = IDX[w]
    ax.annotate(w, (target_norm2[k], norm2[k]), textcoords="offset points",
                xytext=(4, 4), fontsize=9)
ax.set_xlabel("$-\\log P(w)$")
ax.set_ylabel("$\\|v_w\\|^2$")
ax.set_title("模长平方近似词的重要性")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
order_n = np.argsort(norm2)
colors = ["#C44E52" if i < 6 else "#4C72B0" for i in range(V)]
ax.bar(range(V), np.sqrt(norm2)[order_n], color=colors)
ax.set_xticks(range(V))
ax.set_xticklabels([WORDS[i] for i in order_n], rotation=60, fontsize=8)
ax.set_ylabel("$\\|v_w\\|$")
ax.set_title("停用词（红）模长最小")
ax.grid(alpha=0.3, axis="y")

ax = axes[2]
labels = ["同词乱序", "无关句子"]
vals = [cos(va, vb), cos(va, vc)]
ax.bar(labels, vals, color=["#55A868", "#C44E52"])
ax.set_ylim(-0.2, 1.05)
ax.set_ylabel("句向量余弦")
ax.set_title("求和句向量对词序不敏感")
for k, v in enumerate(vals):
    ax.text(k, v + 0.03, "%.4f" % v, ha="center", fontsize=9)
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_03_wordvec_results.png"),
            dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_03_wordvec_results.png")
