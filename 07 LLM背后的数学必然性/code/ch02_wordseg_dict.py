# -*- coding: utf-8 -*-
"""
深度学习分词只需一个词典：随机组合语料 = unigram 语言模型的精确采样，
所以"学到的"就是最大概率切分（Viterbi），标注语料并非必要。
（苏剑林《【中文分词系列】7. 深度学习分词？只需一个词典！》 https://spaces.ac.cn/archives/4245）

论证链条：

  按词频 p(w) 独立抽词拼句  =>  句子的真实分布就是 P(w_1..w_n)=∏ p(w_i)
  在这样的数据上训练逐字标注器  =>  它的 argmax 路径收敛到
        argmax_c Σ_i log p(w_i)          （c 遍历所有切分）
  这恰好就是词典分词 / 动态规划。独立性假设不成立时，剩下的偏差来自
  词频本身携带的"词长偏好"，而词频已经在词典里。

脚本核验：无偏采样的 KL 收敛速率、伪语料的 bigram 互信息≈0、
组合歧义句在 unigram 下的得分差、以及词表覆盖率。

运行：python ch02_wordseg_dict.py
"""

import os
import math
from collections import Counter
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

rng = np.random.default_rng(4245)
out_dir = os.path.dirname(os.path.abspath(__file__))

# 词频表：每百万词中的出现次数
FREQ = {
    "的": 50000, "和": 20000, "是": 18000, "在": 15000, "了": 12000,
    "结": 3000, "婚": 2800, "未": 900, "结婚": 800,
    "尚未": 200, "和尚": 120, "婚的": 0.5,
    "科学": 600, "空间": 550, "分词": 400, "词典": 350,
    "语言": 1500, "模型": 1400, "学习": 2000, "数据": 1800,
    "文本": 900, "句子": 700, "词语": 500, "方法": 2200,
    "系统": 1900, "技术": 1600, "问题": 2100, "结果": 1700,
    "训练": 1100, "预测": 800, "概率": 750, "分布": 650,
    "统计": 700, "频率": 420, "平滑": 260, "汉语": 380,
    "中文": 820, "新词": 300, "发现": 950, "网络": 1300,
}
words = list(FREQ.keys())
freq = np.array([FREQ[w] for w in words], dtype=float)
p = freq / freq.sum()

H = -(p * np.log(p)).sum()
print("=== 词典就是一个 unigram 语言模型 ===")
print("词表大小 V=%d，unigram 熵 H(p)=%.4f nats（%.4f bits）"
      % (len(words), H, H / math.log(2)))
print("均匀分布对照：log V = %.4f nats" % math.log(len(words)))

# ----------------------------------------------------------------------
# 1. 独立采样：经验分布以 O(1/n) 的 KL 收敛
# ----------------------------------------------------------------------
print("\n=== 随机组合语料：经验词频的 KL 收敛 ===")
ns = np.array([200, 500, 1000, 2000, 5000, 10000, 20000, 50000])
kls = []
for n in ns:
    idx = rng.choice(len(words), size=n, p=p)
    cnt = np.bincount(idx, minlength=len(words)).astype(float)
    q = cnt / n
    mask = q > 0
    kl = float((q[mask] * np.log(q[mask] / p[mask])).sum())
    kls.append(kl)
    print("n=%6d：KL(p_hat||p) = %.6f" % (n, kl))
slope = np.polyfit(np.log(ns), np.log(kls), 1)[0]
print("log-log 斜率 = %.4f（理论 (V-1)/(2n) 给出 -1）" % slope)

# ----------------------------------------------------------------------
# 2. 伪语料的 bigram 互信息：构造上恒为 0
# ----------------------------------------------------------------------
print("\n=== 伪语料只有 unigram 信息：词级 bigram 互信息 ≈ 0 ===")
seq = rng.choice(len(words), size=200000, p=p)
pair = Counter(zip(seq[:-1], seq[1:]))
uni = Counter(seq)
Np = len(seq) - 1
mis = []
for (a, b), c in pair.most_common(50):
    pab = c / Np
    mi = math.log(pab / ((uni[a] / Np) * (uni[b] / Np)))
    mis.append(abs(mi))
print("最高频 50 个 bigram 的 |I(a;b)| 最大值 = %.4f nats，均值 = %.4f"
      % (max(mis), float(np.mean(mis))))
print("（真实中文语料的词级互信息量级在 1 nats 以上，这里只剩采样噪声）")

# ----------------------------------------------------------------------
# 3. 组合歧义：unigram 得分直接分出胜负
# ----------------------------------------------------------------------
print("\n=== 组合歧义：'结婚的和尚未结婚的' ===")
segA = ["结婚", "的", "和尚", "未", "结婚", "的"]
segB = ["结", "婚的", "和", "尚未", "结婚", "的"]
sent = "结婚的和尚未结婚的"
assert "".join(segA) == sent and "".join(segB) == sent


def score(seg):
    return sum(math.log(FREQ[w] / 1e6) for w in seg), [math.log(FREQ[w] / 1e6)
                                                       for w in seg]


sA, partsA = score(segA)
sB, partsB = score(segB)
print("切分 A（结婚/的/和尚/未/...）得分 %+.4f" % sA)
print("切分 B（结/婚的/和/尚未/...）得分 %+.4f" % sB)
print("A 胜出 %.4f nats，即似然比 %.1f 倍" % (sA - sB, math.exp(sA - sB)))

# ----------------------------------------------------------------------
# 4. 词表覆盖率：Zipf 头重脚轻
# ----------------------------------------------------------------------
order = np.argsort(-freq)
cum = np.cumsum(freq[order]) / freq.sum()
print("\n=== 词表覆盖率 ===")
for k in [10, 20, 40]:
    print("前 %2d 个词（%.1f%% 词表）覆盖 %.2f%% 的 token"
          % (k, 100.0 * k / len(words), 100 * cum[k - 1]))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))

ax = axes[0]
ax.plot(np.log10(ns), np.log10(kls), "o-", color="#2b6cb0", label="实测 KL")
ax.plot(np.log10(ns), np.log10((len(words) - 1) / (2.0 * ns)), "--",
        color="#c53030", label="$V/(2n)$")
ax.set_xticks([np.log10(v) for v in [200, 1000, 5000, 50000]])
ax.set_xticklabels(["200", "1000", "5000", "50000"])
ax.set_xlabel("采样词数 $n$（对数刻度）")
ax.set_ylabel("$\\log_{10}\\mathrm{KL}(\\hat p\\|p)$")
ax.set_title("独立采样的偏差按 $1/n$ 消失")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[1]
labels = ["A: 结婚/的/和尚/未", "B: 结/婚的/和/尚未"]
vals = [sA, sB]
bars = ax.bar(range(2), vals, color=["#2b6cb0", "#c53030"], width=0.55)
for r, v in zip(bars, vals):
    ax.text(r.get_x() + r.get_width() / 2, v - 1.2, "%+.2f" % v,
            ha="center", color="white", fontsize=9)
ax.set_xticks(range(2))
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("$\\sum\\log p(w)$ (nats)")
ax.set_title("组合歧义由词频直接裁决")
ax.grid(alpha=0.25, axis="y")

ax = axes[2]
ranks = np.arange(1, len(words) + 1)
ax.plot(np.log10(ranks), 100 * cum, "o-", ms=3, color="#2b6cb0")
ax.set_xticks([0, 1, np.log10(len(words))])
ax.set_xticklabels(["1", "10", str(len(words))])
ax.set_xlabel("词频排名（对数刻度）")
ax.set_ylabel("累计覆盖率 (%)")
ax.set_title("Zipf 头重脚轻：少数词覆盖多数 token")
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_02_wordseg_dict.png"), dpi=150,
            bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_02_wordseg_dict.png")
