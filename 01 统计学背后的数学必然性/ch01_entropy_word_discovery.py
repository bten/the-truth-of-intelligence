# -*- coding: utf-8 -*-
"""
第1章 前沿进展配套代码：新词发现的信息熵方法（凝固度 + 左右邻信息熵）
复现科学空间《新词发现的信息熵方法与实现》(archives/3491) 的两个判据：
  凝固度(支持度)：PMI = N·cnt(w) / (cnt(left)·cnt(right)) > min_support
  自由度：左邻熵 H(L|w) 与右邻熵 H(R|w) 都 > min_s
在一个小型语料上验证：真词（如"信息""熵"组合）同时满足两判据，
跨词搭配因邻接退化或凝固度低而被排除。
"""
import os
import math
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3491)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 合成语料：重复句子，植入真词"信息熵""新词发现"，其余为随机背景字
sentences = [
    "信息熵是新词发现的核心判据",
    "新词发现依赖信息熵与自由度",
    "用信息熵方法做新词发现很有效",
    "信息熵衡量不确定性",
    "新词发现需要统计与信息熵",
    "语言模型与信息熵密切相关",
]
corpus = "".join(sentences)
N = len(corpus)

def entropy(counter):
    tot = sum(counter.values())
    if tot == 0: return 0.0
    return -sum((c/tot)*math.log(c/tot) for c in counter.values())

def cohesion(word):
    """PMI 近似：N*cnt(w)/(cnt(w_left_part)*cnt(w_right_part))，取所有切分点的最小值"""
    m = len(word)
    vals = []
    for k in range(1, m):
        l, r = word[:k], word[k:]
        cl = corpus.count(l)
        cr = corpus.count(r)
        cw = corpus.count(word)
        if cl and cr and cw:
            vals.append(N*cw/(cl*cr))
    return min(vals) if vals else 0.0

def freedom(word):
    lefts, rights = Counter(), Counter()
    for i in range(len(corpus)-len(word)):
        if corpus[i:i+len(word)] == word:
            lefts[corpus[i-1] if i > 0 else '#'] += 1
            rights[corpus[i+len(word)] if i+len(word) < len(corpus) else '#'] += 1
    return entropy(lefts), entropy(rights)

words = ["信息熵", "新词发现", "核心判据", "的核", "发现依", "熵是", "很有效"]
print("=" * 60)
print("词         凝固度(PMI)   左邻熵    右邻熵   判定")
records = []
for w in words:
    co = cohesion(w)
    hl, hr = freedom(w)
    keep = co > 5 and hl > 1.0 and hr > 1.0
    records.append((w, co, hl, hr, keep))
    print("  %-6s  %8.3f  %7.3f  %7.3f   %s" % (w, co, hl, hr, "保留" if keep else "剔除"))

# 可视化散点：凝固度 vs 邻域熵（取左右较小者）
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for w, co, hl, hr, keep in records:
    color = 'tab:red' if keep else 'tab:gray'
    ax.scatter(co, min(hl, hr), s=90, color=color, alpha=.8)
    ax.annotate(w, (co, min(hl, hr)), textcoords='offset points', xytext=(5, 5))
ax.axvline(5, color='r', ls='--'); ax.axhline(1.0, color='r', ls='--')
ax.set_xlabel('凝固度 PMI'); ax.set_ylabel('邻域熵 min(H左,H右)')
ax.set_title('新词发现双判据：右下角之外的候选被保留')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_01_01_entropy_word_discovery.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
