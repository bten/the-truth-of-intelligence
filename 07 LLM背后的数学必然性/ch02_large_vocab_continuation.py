# -*- coding: utf-8 -*-
"""
大词表语言模型的续写问题与“回退一步 + 前缀搜索”对策
参考：苏剑林《大词表语言模型在续写任务上的一个问题及对策》
      https://spaces.ac.cn/archives/9762

四个数值事实：
  1) 大词表把整句合并成一个 token，压缩率显著提高（本例达 7.23 bytes/token）；
  2) 但被合并的片段作为独立 token 时在训练集中出现 0 次，续写概率为 0；
  3) 回退一步后对“白云”做前缀搜索，可得到 {白云、白云机场、白云山} 三个候选；
  4) 用模型对候选重新归一化，概率恢复为 0.75 / 0.25，续写问题消失。

运行：python ch02_large_vocab_continuation.py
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
    plt.rcParams['mathtext.fontset'] = 'dejavusans'
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)

# 词表：既有合并后的大 token，也有拆开的小 token
vocab = ["白云机场", "白云山", "白云", "广州", "的", "机场", "山", "很", "大",
         "import numpy as np", "import", " numpy", " as", " np", " os"]
vocab.sort(key=len, reverse=True)

corpus = ["广州的白云机场", "广州的白云机场", "广州的白云机场", "广州的白云山",
          "白云机场很大", "白云山很高", "import numpy as np", "import numpy as np",
          "import os"]


def greedy(text):
    """最长匹配分词，模拟大词表的“能合就合”"""
    toks, i = [], 0
    while i < len(text):
        for w in vocab:
            if text.startswith(w, i):
                toks.append(w)
                i += len(w)
                break
        else:
            toks.append(text[i])
            i += 1
    return toks


docs = [greedy(s) for s in corpus]
print("=== 分词结果（最长匹配）===")
for s, d in zip(corpus, docs):
    print("%-20s -> %s" % (s, "/".join(d)))

bytes_all = sum(len(s.encode("utf-8")) for s in corpus)
toks_all = sum(len(d) for d in docs)
print("\n压缩率 = %.2f bytes/token（%d 字节 / %d tokens）" % (bytes_all / toks_all, bytes_all, toks_all))

# ---------- bigram 统计 ----------
bigram = {}
for d in docs:
    for a, b in zip(d[:-1], d[1:]):
        bigram[(a, b)] = bigram.get((a, b), 0) + 1


def next_dist(ctx):
    d = {b: c for (a, b), c in bigram.items() if a == ctx}
    tot = sum(d.values())
    return {k: v / tot for k, v in d.items()} if tot else {}


print("\n=== 问题：输入“广州的白云” ===")
prefix = "广州的白云"
toks = greedy(prefix)
print("分词结果 = %s" % "/".join(toks))
ctx = toks[-1]
print("P(· | %s) = %s（训练集中该 token 出现 %d 次）"
      % (ctx, next_dist(ctx) or "空分布", sum(1 for d in docs for t in d if t == ctx)))
print("因此 P(机场 | 白云) = 0，模型无法续写出“广州的白云机场”")

# ---------- 对策：回退一步 + 前缀搜索 ----------
print("\n=== 对策：回退一步并做前缀搜索 ===")
back = toks[:-1]
tail = toks[-1]
print("回退后的上下文 = %s，待搜索前缀 = %s" % ("/".join(back) or "<空>", tail))
cands = [w for w in vocab if w.startswith(tail)]
print("前缀搜索结果 = %s" % cands)
ctx2 = back[-1]
dist = next_dist(ctx2)
probs = np.array([dist.get(w, 0.0) for w in cands])
probs = probs / probs.sum() if probs.sum() > 0 else np.ones(len(cands)) / len(cands)
print("条件概率 = %s" % dict(zip(cands, np.round(probs, 4))))
print("归一化后 P(白云机场 | 的) = %.2f，P(白云山 | 的) = %.2f"
      % (probs[cands.index("白云机场")], probs[cands.index("白云山")]))
pick = rng.choice(cands, p=probs)
print("一次采样结果 = %s，输出剩余部分 = %s，拼回文本 = %s"
      % (pick, pick[len(tail):], "".join(back) + pick))

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
names = ["拆分成 4 个 token", "合并成 1 个 token"]
lens = [4, 1]
axes[0].bar(names, lens, color=["tab:orange", "tab:blue"])
for i, v in enumerate(lens):
    axes[0].text(i, v + 0.3, "%d token" % v, ha="center")
axes[0].set_ylabel("token 数")
axes[0].set_title("同一句话在大词表下的 token 数")

labels = ["问题：P(机场|白云)", "对策：P(白云机场|的)", "对策：P(白云山|的)"]
vals = [0.0, float(probs[cands.index("白云机场")]), float(probs[cands.index("白云山")])]
axes[1].bar(labels, vals, color=["tab:red", "tab:blue", "tab:green"])
axes[1].set_ylabel("概率")
axes[1].set_title("回退一步后概率恢复正常")
axes[1].tick_params(axis="x", labelsize=9)
axes[1].grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_07_02_large_vocab_continuation.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_02_large_vocab_continuation.png")
