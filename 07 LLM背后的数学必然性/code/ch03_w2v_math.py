# -*- coding: utf-8 -*-
"""
《不可思议的Word2Vec》1.数学原理
（苏剑林 https://spaces.ac.cn/archives/4299）

Word2Vec = 两个训练方案（CBOW / Skip-Gram）× 两个提速手段（层次 Softmax / 负采样）。
脚本用一棵平衡二叉树验证层次 Softmax 的归一化恒等式，并比较它与全 Softmax 的
单次预测代价；再用均匀负采样估计全 Softmax 的梯度，观察估计精度随负样本数的变化。

运行：python ch03_w2v_math.py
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

rng = np.random.default_rng(4299)
out_dir = os.path.dirname(os.path.abspath(__file__))

V, DIM = 64, 8
DEPTH = 6                      # 2**6 = 64，平衡二叉树
X = rng.normal(size=(V, DIM)) / np.sqrt(DIM)
W_out = rng.normal(size=(V, DIM)) / np.sqrt(DIM)
THETA = rng.normal(size=(V, DIM)) / np.sqrt(DIM)   # 内部节点向量，编号 1..V-1


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def path_of(leaf):
    """平衡二叉树：叶子的二进制编码即根到叶的路径，bit=1 走正类。"""
    bits = [(leaf >> (DEPTH - 1 - t)) & 1 for t in range(DEPTH)]
    out, node = [], 1
    for b in bits:
        out.append((node, b))
        node = node * 2 + b
    return out


def hsoftmax(x, leaf):
    p = 1.0
    for node, b in path_of(leaf):
        s = sigmoid(x @ THETA[node])
        p *= s if b == 1 else (1.0 - s)
    return p


# ---- 1. 层次 Softmax 的归一化：叶概率之和恒为 1 ----
x0 = X[0]
leaf_probs = np.array([hsoftmax(x0, i) for i in range(V)])
print("=== 层次 Softmax ===")
print("叶概率之和 = %.15f，最大偏差 = %.3e"
      % (leaf_probs.sum(), abs(leaf_probs.sum() - 1.0)))
print("平均路径长度 = %d，全 Softmax 代价 V = %d，压缩比 = %.3f"
      % (DEPTH, V, V / DEPTH))

# ---- 2. 负采样梯度与全 Softmax 梯度 ----
z = W_out @ x0
p_full = np.exp(z - z.max())
p_full /= p_full.sum()
target = 3
exact = W_out[target] - p_full @ W_out
exact_nce = sigmoid(-x0 @ W_out[target]) * W_out[target]
mask = np.ones(V, bool)
mask[target] = False
exact_nce = exact_nce - np.sum(sigmoid(W_out[mask] @ x0)[:, None] * W_out[mask], axis=0)

print("\n=== 负采样梯度估计（目标词 id=%d）===" % target)
print("注意：负采样是二分类目标，它的全负样本梯度与 softmax 梯度并不同向，")
print("二者余弦 = %.6f" % (exact_nce @ exact / (np.linalg.norm(exact_nce) * np.linalg.norm(exact))))
for k in [1, 4, 16, 64]:
    cs, cs_sm, norms = [], [], []
    for _ in range(300):
        neg = rng.choice(V, size=k, replace=False)
        est = sigmoid(-x0 @ W_out[target]) * W_out[target]
        est = est - V * np.mean([sigmoid(x0 @ W_out[j]) * W_out[j] for j in neg], axis=0)
        cs.append(est @ exact_nce / (np.linalg.norm(est) * np.linalg.norm(exact_nce)))
        cs_sm.append(est @ exact / (np.linalg.norm(est) * np.linalg.norm(exact)))
        norms.append(np.linalg.norm(est) / np.linalg.norm(exact_nce))
    print("k=%2d：与全负样本梯度的 cos = %.6f，与 softmax 梯度的 cos = %.4f，模长比 = %.4f"
          % (k, np.mean(cs), np.mean(cs_sm), np.mean(norms)))

# ---- 3. CBOW / Skip-Gram 的样本数 ----
T, C = 10 ** 6, 10
print("\n=== 两种训练方案 ===")
print("词数 T = %d，窗口 c = %d：CBOW 样本 %d 个，Skip-Gram 样本 %d 个"
      % (T, C, T, 2 * C * T))
print("参数量：输入词向量 %d，输出节点向量 %d" % (V * DIM, V * DIM))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

ax = axes[0]
vs = [64, 10 ** 3, 10 ** 5, 10 ** 6]
exact_cost = vs
hier_cost = [np.log2(v) for v in vs]
idx = np.arange(len(vs))
ax.bar(idx - 0.2, exact_cost, 0.4, label="全 Softmax $O(|V|)$", color="#C44E52")
ax.bar(idx + 0.2, hier_cost, 0.4, label="层次 Softmax $O(\\log|V|)$", color="#4C72B0")
ax.set_yscale("log")
ax.set_xticks(idx)
ax.set_xticklabels(["64", "$10^3$", "$10^5$", "$10^6$"])
ax.set_xlabel("词表大小 $|V|$")
ax.set_ylabel("单次预测代价（对数轴）")
ax.set_title("层次 Softmax 把 $|V|$ 换成 $\\log_2|V|$")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
ks = [1, 2, 4, 8, 16, 32, 64]
cos_vals = []
for k in ks:
    c = []
    for _ in range(200):
        neg = rng.choice(V, size=k, replace=False)
        est = sigmoid(-x0 @ W_out[target]) * W_out[target]
        est = est - V * np.mean([sigmoid(x0 @ W_out[j]) * W_out[j] for j in neg], axis=0)
        c.append(est @ exact_nce / (np.linalg.norm(est) * np.linalg.norm(exact_nce)))
    cos_vals.append(np.mean(c))
ax.plot(ks, cos_vals, "o-", color="#55A868")
ax.set_xscale("log", base=2)
ax.set_xlabel("负样本数 $k$")
ax.set_ylabel("与全负样本梯度的余弦")
ax.set_title("负采样：$k$ 越大，梯度越准")
ax.set_ylim(0, 1.02)
ax.grid(alpha=0.3)

ax = axes[2]
ax.scatter(p_full, leaf_probs, s=14, alpha=0.7, color="#8172B2")
lim = [min(p_full.min(), leaf_probs.min()), max(p_full.max(), leaf_probs.max())]
ax.plot(lim, lim, "--", color="#C44E52", lw=1)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("全 Softmax 概率")
ax.set_ylabel("层次 Softmax 概率")
ax.set_title("两种归一化给出不同的概率值")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_03_w2v_math.png"), dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_03_w2v_math.png")
