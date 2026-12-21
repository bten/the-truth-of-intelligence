# -*- coding: utf-8 -*-
"""
新词发现：内部凝固度（PMI）与外部自由度（左右熵）为什么必须同时存在
（苏剑林《重新写了之前的新词发现算法：更快更好的新词发现》 https://spaces.ac.cn/archives/6920）

候选串 w 的凝固度取所有切分上的最小点互信息
    cohesion(w) = min_split log [ p(w) / (p(left) p(right)) ]，
自由度取左右邻接字符熵的较小者
    freedom(w) = min( H(L|w), H(R|w) )。
脚本在合成语料上同时计算两者，核验"只有凝固度会把词内片段当成词，
只有自由度会把高频单字当成词"，并给出 MDL 判据的账本。

运行：python ch03_word_discovery_pmi_entropy.py
"""

import os
import math
from collections import Counter, defaultdict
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

rng = np.random.default_rng(6920)
out_dir = os.path.dirname(os.path.abspath(__file__))

WORDS = ["ab", "cde", "fg", "hij", "klm"]
PROB = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
PROB = PROB / PROB.sum()

# 生成语料：词与词直接拼接，字母集合互不重叠，便于把"词内片段"和"跨词片段"分开
N_WORDS = 80000
tokens = rng.choice(len(WORDS), size=N_WORDS, p=PROB)
text = "".join(WORDS[i] for i in tokens)
L = len(text)

# 各长度的滑窗计数
cnt = {k: Counter(text[i:i + k] for i in range(L - k + 1)) for k in [1, 2, 3]}
Ck = {k: L - k + 1 for k in [1, 2, 3]}


def pmi(w):
    """所有切分上的最小 PMI（nats）。"""
    k = len(w)
    if k == 1:
        return 0.0
    best = np.inf
    for a in range(1, k):
        left, right = w[:a], w[a:]
        cw = cnt[k][w]
        cl = cnt[a][left]
        cr = cnt[k - a][right]
        if cw == 0 or cl == 0 or cr == 0:
            return -np.inf
        val = math.log((cw / Ck[k]) / ((cl / Ck[a]) * (cr / Ck[k - a])))
        best = min(best, val)
    return best


def entropy(counter):
    total = sum(counter.values())
    if total == 0:
        return 0.0
    return -sum((v / total) * math.log(v / total) for v in counter.values())


left = defaultdict(Counter)
right = defaultdict(Counter)
for k in [2, 3]:
    for i in range(L - k + 1):
        w = text[i:i + k]
        if i > 0:
            left[w][text[i - 1]] += 1
        if i + k < L:
            right[w][text[i + k]] += 1


def freedom(w):
    return min(entropy(left[w]), entropy(right[w]))


print("=== 真词与假词的凝固度 / 自由度 ===")
records = {}
for w in WORDS + ["cd", "de", "hi", "ij"]:
    records[w] = (cnt[len(w)][w], pmi(w), freedom(w))
    print("%-4s count=%6d  cohesion=%8.4f  freedom=%8.4f"
          % (w, cnt[len(w)][w], pmi(w), freedom(w)))

print("\n=== 只用凝固度排序 vs 凝固度+自由度排序 ===")
cands = [w for k in [2, 3] for w in cnt[k] if cnt[k][w] >= 200]
pmi_only = sorted(cands, key=lambda w: (-pmi(w), -cnt[len(w)][w], w))[:5]
both = sorted(cands, key=lambda w: (-(pmi(w) + freedom(w)), -cnt[len(w)][w], w))[:5]
print("PMI only top5：%s" % pmi_only)
print("PMI+free top5：%s" % both)
hit_pmi = sum(w in WORDS for w in pmi_only)
hit_both = sum(w in WORDS for w in both)
print("真词命中：PMI only %d/5，PMI+free %d/5" % (hit_pmi, hit_both))

print("\n=== MDL 账本：保留该词省下的编码长度 vs 存储切分的代价 ===")
for w in ["ab", "cde", "cd"]:
    k = len(w)
    gain = cnt[k][w] * pmi(w)
    cost = (k - 1) * math.log(Ck[k])
    print("%-4s n_w=%6d  总增益=%10.2f  nats，模型代价=%6.2f  nats，净增益=%10.2f"
          % (w, cnt[k][w], gain, cost, gain - cost))

print("\n=== 跨词 bigram：凝固度接近 0 ===")
cross = ["bc", "bf", "bh", "bk", "ef", "eh"]
for w in cross:
    if cnt[2][w] > 0:
        print("%-4s count=%6d  cohesion=%8.4f  freedom=%8.4f"
              % (w, cnt[2][w], pmi(w), freedom(w)))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

ax = axes[0]
labels = WORDS + ["cd", "de"]
xs = np.arange(len(labels))
vals = [pmi(w) for w in labels]
colors = ["#4C72B0"] * len(WORDS) + ["#C44E52"] * 2
ax.bar(xs, vals, color=colors)
ax.set_xticks(xs)
ax.set_xticklabels(labels)
ax.set_ylabel("cohesion (nats)")
ax.set_title("凝固度：词内片段与真词一样高")
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
vals = [freedom(w) for w in labels]
ax.bar(xs, vals, color=colors)
ax.set_xticks(xs)
ax.set_xticklabels(labels)
ax.set_ylabel("freedom (nats)")
ax.set_title("自由度：词内片段的边界熵为 0")
ax.grid(alpha=0.3, axis="y")

ax = axes[2]
all_w = WORDS + ["cd", "de", "hi", "ij"]
for w in all_w:
    is_word = w in WORDS
    ax.scatter(freedom(w), pmi(w), s=80,
               color="#4C72B0" if is_word else "#C44E52",
               label="真词" if is_word else "词内片段")
    ax.annotate(w, (freedom(w), pmi(w)), textcoords="offset points",
                xytext=(4, 4), fontsize=9)
ax.set_xlabel("freedom (nats)")
ax.set_ylabel("cohesion (nats)")
ax.set_title("两个判据缺一不可")
handles, labs = ax.get_legend_handles_labels()
uniq = dict(zip(labs, handles))
ax.legend(uniq.values(), uniq.keys())
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_03_word_discovery.png"), dpi=150)
print("\n图已保存：fig_07_03_word_discovery.png")
