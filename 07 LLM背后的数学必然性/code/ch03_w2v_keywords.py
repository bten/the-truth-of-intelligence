# -*- coding: utf-8 -*-
"""
《不可思议的Word2Vec》3.提取关键词
（苏剑林 https://spaces.ac.cn/archives/4316）

关键词被定义为"最能让人猜出原文的词"：
    keywords = argmax_w p(s|w),  p(s|w) = prod_k p(w_k|w)
在 Skip-Gram + 层次 Softmax 下，log p(w_k|w_i) 就是根到叶路径上各节点
对数概率之和。脚本在一份小语料上真的训练一个这样的模型，复算关键词排序，
并验证两条恒等式：叶概率归一、节点对数概率的两种写法逐位相等。

运行：python ch03_w2v_keywords.py
"""

import os
import heapq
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

rng = np.random.default_rng(4316)
out_dir = os.path.dirname(os.path.abspath(__file__))

CORPUS = [
    ["太阳", "是", "一颗", "恒星"],
    ["地球", "是", "一颗", "行星"],
    ["月亮", "是", "地球", "的", "卫星"],
    ["恒星", "发出", "光和热"],
    ["行星", "围绕", "恒星", "运转"],
    ["卫星", "围绕", "行星", "运转"],
    ["太阳", "照亮", "地球"],
    ["地球", "孕育", "生命"],
    ["恒星", "的", "能量", "来自", "核聚变"],
    ["行星", "的", "表面", "温度", "较低"],
    ["太阳", "的", "温度", "很高"],
    ["地球", "的", "表面", "有", "水"],
    ["一颗", "苹果"], ["一颗", "种子"], ["一颗", "星球"],
    ["一颗", "子弹"], ["一颗", "心"], ["一颗", "珍珠"],
    ["他", "是", "老师"], ["她", "是", "医生"],
    ["这", "是", "书"], ["那", "是", "车"],
    ["恒星", "点燃", "核聚变"], ["行星", "反射", "阳光"],
]
words = sorted({w for s in CORPUS for w in s})
V = len(words)
IDX = {w: i for i, w in enumerate(words)}
DIM, WINDOW, EPOCHS, LR = 8, 2, 1200, 0.005

freq = np.array([sum(s.count(w) for s in CORPUS) for w in words], dtype=float)


def build_tree(freqs):
    heap = [(f, i) for i, f in enumerate(freqs)]
    heapq.heapify(heap)
    children, nid = {}, V
    while len(heap) > 1:
        f1, a = heapq.heappop(heap)
        f2, b = heapq.heappop(heap)
        children[nid] = (a, b)
        heapq.heappush(heap, (f1 + f2, nid))
        nid += 1
    paths = {}

    def dfs(node, path):
        if node < V:
            paths[node] = path
            return
        l, r = children[node]
        dfs(l, path + [(node, 0)])     # 左：概率 sigmoid(z)
        dfs(r, path + [(node, 1)])     # 右：概率 sigmoid(-z)
    dfs(heap[0][1], [])
    return paths, nid


PATHS, N_NODE = build_tree(freq)
X = rng.normal(scale=0.1, size=(V, DIM))
THETA = rng.normal(scale=0.1, size=(N_NODE, DIM))


def sigmoid(z):
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def log_prob(o, i):
    """log p(w_o | w_i)，逐节点累加。"""
    total = 0.0
    for node, d in PATHS[o]:
        z = np.clip(X[i] @ THETA[node], -30.0, 30.0)
        total += -np.logaddexp(0.0, -z) - d * z
    return total


pairs = []
for s in CORPUS:
    ids = [IDX[w] for w in s]
    for a in range(len(ids)):
        for b in range(max(0, a - WINDOW), min(len(ids), a + WINDOW + 1)):
            if a != b:
                pairs.append((ids[a], ids[b]))

losses = []
for ep in range(EPOCHS):
    rng.shuffle(pairs)
    tot = 0.0
    for i, o in pairs:
        tot -= log_prob(o, i)
        for node, d in PATHS[o]:
            z = np.clip(X[i] @ THETA[node], -30.0, 30.0)
            g = (1 - d) - sigmoid(z)    # dlogp/dz
            THETA[node] += LR * g * X[i]
            X[i] += LR * g * THETA[node]
    losses.append(tot / len(pairs))

print("=== 训练 ===")
print("词表 V = %d，内部节点 %d 个，样本对 %d 个" % (V, N_NODE - V, len(pairs)))
print("平均负对数似然：第 1 轮 %.4f，第 %d 轮 %.4f"
      % (losses[0], EPOCHS, losses[-1]))


def keywords(sent, topn=4):
    ids = [IDX[w] for w in sent if w in IDX]
    scores = {w: sum(log_prob(o, w) for o in ids) for w in ids}
    return sorted([(words[w], sc) for w, sc in scores.items()], key=lambda kv: -kv[1])[:topn]


sent = ["太阳", "是", "一颗", "恒星"]
print("\n=== 关键词（“%s”）===" % "".join(sent))
for w, sc in keywords(sent):
    print("%s：%.6f" % (w, sc))

# ---- 恒等式 ----
print("\n=== 恒等式核验 ===")
i0 = IDX["太阳"]
probs = np.array([np.exp(log_prob(o, i0)) for o in range(V)])
print("sum_o p(o|太阳) = %.15f，偏差 = %.3e" % (probs.sum(), abs(probs.sum() - 1)))
res = []
for o in range(V):
    for node, d in PATHS[o]:
        z = X[i0] @ THETA[node]
        direct = np.log(sigmoid(z)) if d == 0 else np.log(sigmoid(-z))
        res.append(abs(direct - (-np.log1p(np.exp(-z)) - d * z)))
print("两种节点对数概率写法的最大偏差 = %.3e" % max(res))
print("关键词排序的耗时：逐词打分 O(N^2) = %d 次转移，TF-IDF 为 O(N) = %d 次"
      % (len(sent) ** 2, len(sent)))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

ax = axes[0]
kw = keywords(sent, 4)[::-1]
ax.barh([w for w, _ in kw], [-sc for _, sc in kw], color="#4C72B0")
ax.set_xlabel("$-\\sum_k \\log p(w_k|w)$")
ax.set_title("关键词：分数越小越关键")
ax.grid(alpha=0.3, axis="x")

ax = axes[1]
order = np.argsort(-probs)[:10]
ax.bar(range(len(order)), probs[order], color="#55A868")
ax.set_xticks(range(len(order)))
ax.set_xticklabels([words[i] for i in order], rotation=50, fontsize=8)
ax.set_ylabel("$p(w|\\mathrm{太阳})$")
ax.set_title("层次 Softmax 的条件分布")
ax.grid(alpha=0.3, axis="y")

ax = axes[2]
ax.plot(losses, color="#C44E52", lw=1.2)
ax.set_xlabel("迭代轮次")
ax.set_ylabel("平均负对数似然")
ax.set_title("Skip-Gram + 层次 Softmax 收敛")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_03_w2v_keywords.png"), dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_03_w2v_keywords.png")
