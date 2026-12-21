# -*- coding: utf-8 -*-
"""
基于切分的新词发现：先按凝固度断开，再数词频
（苏剑林《【中文分词系列】2. 基于切分的新词发现》 https://spaces.ac.cn/archives/3913）

思路反过来：不去枚举 1~n 字片段算凝固度和边界熵，而是
  1. 只算相邻两字的凝固度 log P(a,b)/(P(a)P(b))；
  2. 凝固度低于阈值 α 的地方直接断开——这一步就是"粗分词"；
  3. 在切好的片段上数频数，频数过线且不在基础词典里的，就是新词。

这样做的代价是边界熵被丢掉了，收益是候选长度不受限、计算量线性。
脚本在一个合成长文本上量化这个 trade-off：召回、精确率、通过率，
以及"内部对的凝固度"与"跨边界对的凝固度"到底差多少。

运行：python ch02_seg_new_word.py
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
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

out_dir = os.path.dirname(os.path.abspath(__file__))
rng = np.random.RandomState(3913)

# ----------------------------------------------------------------------
# 1. 背景词典与待发现的新词
# ----------------------------------------------------------------------
FUNC = ["的", "了", "和", "是", "在", "有", "与", "及"]
BASE = ["科学", "研究", "数据", "模型", "系统", "方法", "分析", "结果",
        "问题", "过程", "结构", "文本", "语言", "词语", "句子", "算法",
        "训练", "学习", "网络", "参数", "词典", "分词", "标注", "序列",
        "概率", "分布", "统计", "特征", "样本", "实验", "计算机", "程序",
        "函数", "变量", "矩阵", "向量", "空间", "时间", "信息", "信号",
        "图像", "语音", "知识", "推理", "逻辑", "规则", "模型", "任务",
        "性能", "误差", "梯度", "优化", "目标", "类别", "预测", "评价",
        "苯", "基团", "化合", "反应"]      # 与部分新词共享字，压低内部凝固度
BASE = list(dict.fromkeys(BASE))

# 18 个待发现的专业新词；"基/苯/化"在基础词中也出现，PMI 不再一枝独秀
NEW = ["羟基", "羧基", "苯环", "酰胺", "酯化", "羰基", "氰基", "硫醇",
       "磷脂", "甾体", "萜烯", "卟啉", "嘌呤", "嘧啶", "吡啶", "呋喃",
       "噻吩", "催化剂"]

bw = {}
for i, w in enumerate(FUNC):
    bw[w] = 9000 - 700 * i
for i, w in enumerate(BASE):
    bw[w] = max(30, int(1400 / (i + 1) ** 0.65))
bwords = list(bw)
bprob = np.array([bw[w] for w in bwords], dtype=float)
bprob /= bprob.sum()

new_freq_target = 40 + rng.randint(0, 61, size=len(NEW))   # 每个新词出现 40~100 次

# ----------------------------------------------------------------------
# 2. 造语料：新词大多被高频虚词夹住（这才符合真实文本）
# ----------------------------------------------------------------------
chunks = []
for _ in range(18000):
    m = rng.randint(5, 11)
    s = [bwords[i] for i in rng.choice(len(bwords), size=m, p=bprob)]
    chunks.append("".join(s))
for w, f in zip(NEW, new_freq_target):
    for _ in range(int(f)):
        pos = rng.randint(0, 9000)
        chunks.insert(pos, "的" + w + "和")
corpus = "".join(chunks)

chars = Counter(corpus)
pairs = Counter(corpus[i:i + 2] for i in range(len(corpus) - 1))
N = len(corpus)
print("=== 语料 ===")
print("总字数 %d，不同字 %d，不同相邻对 %d" % (N, len(chars), len(pairs)))
print("待发现新词 %d 个，目标出现次数 %d~%d"
      % (len(NEW), new_freq_target.min(), new_freq_target.max()))

# ----------------------------------------------------------------------
# 3. 凝固度：log(N * c(ab) / (c(a) c(b)))
# ----------------------------------------------------------------------
def pmi(a, b):
    c_ab = pairs.get(a + b, 0)
    if c_ab == 0:
        return -1e9
    return math.log(N * c_ab / (chars[a] * chars[b]))


# 内部对（真词内部）与跨边界对（虚词与新词之间）的分布
inner = [pmi(w[i], w[i + 1]) for w in NEW for i in range(len(w) - 1)]
cross = [pmi("的", w[0]) for w in NEW] + [pmi(w[-1], "和") for w in NEW]
print("\n=== 凝固度分布 ===")
print("真词内部对：均值 %.4f，最小 %.4f，最大 %.4f"
      % (np.mean(inner), np.min(inner), np.max(inner)))
print("跨边界对  ：均值 %.4f，最小 %.4f，最大 %.4f"
      % (np.mean(cross), np.min(cross), np.max(cross)))
print("内部对高于边界对的比例：%.4f" % np.mean(np.array(inner)[:, None] > np.array(cross)[None, :]))

# ----------------------------------------------------------------------
# 4. 切分 + 词频筛选
# ----------------------------------------------------------------------
def discover(alpha, min_count):
    segs = []
    cur = corpus[0]
    for i in range(len(corpus) - 1):
        if pmi(corpus[i], corpus[i + 1]) >= alpha:
            cur += corpus[i + 1]
        else:
            segs.append(cur)
            cur = corpus[i + 1]
    segs.append(cur)
    cnt = Counter(segs)
    kept = {w: c for w, c in cnt.items() if c >= min_count}
    base = set(BASE) | set(FUNC)
    cand = {w: c for w, c in kept.items() if w not in base and len(w) > 1}
    return len(cnt), len(kept), cand


def score(cand):
    gold = set(NEW)
    hit = {w: cand[w] for w in cand if w in gold}
    prec = len(hit) / max(1, len(cand))
    rec = len(hit) / len(gold)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return len(hit), prec, rec, f1


print("\n=== α 扫描（min_count=10）===")
print("%6s %10s %9s %9s %9s %9s" % ("alpha", "候选数", "命中", "P", "R", "F1"))
rows = []
for alpha in [0.0, 1.0, 3.0, 5.0, 10.0, 20.0]:
    nseg, nkeep, cand = discover(alpha, 10)
    hit, p, r, f = score(cand)
    rows.append((alpha, nseg, nkeep, len(cand), hit, p, r, f))
    print("%6.1f %10d %9d %9.4f %9.4f %9.4f"
          % (alpha, len(cand), hit, p, r, f))

alpha_best = 5.0
print("\n=== min_count 扫描（alpha=%.1f）===" % alpha_best)
print("%6s %10s %9s %9s %9s %9s" % ("min_cnt", "候选数", "命中", "P", "R", "F1"))
rows2 = []
for mc in [2, 5, 10, 20, 40, 80]:
    nseg, nkeep, cand = discover(alpha_best, mc)
    hit, p, r, f = score(cand)
    rows2.append((mc, len(cand), len(cand) / max(1, nkeep), p, r, f))
    print("%6d %10d %9d %9.4f %9.4f %9.4f"
          % (mc, len(cand), hit, p, r, f))

# 通过率：最终候选 / 全部不同片段
nseg, nkeep, cand = discover(alpha_best, 10)
pass_rate = len(cand) / nseg
print("\n=== 通过率 ===")
print("全部分歧片段 %d，频数过线 %d（%.4f），新词候选 %d（占全部 %.6f）"
      % (nseg, nkeep, nkeep / nseg, len(cand), pass_rate))
print("在 %d 个新词中找回 %d 个；候选精确率 %.4f"
      % (len(NEW), score(cand)[0], score(cand)[1]))

# 逐词看找回情况
print("\n=== 逐词结果 ===")
for w in NEW:
    print("%s：真实 %d 次，候选频数 %d，%s"
          % (w, int(new_freq_target[NEW.index(w)]),
             cand.get(w, 0), "命中" if w in cand else "漏掉"))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

ax = axes[0]
bins = np.linspace(-2, 14, 34)
ax.hist(inner, bins=bins, alpha=0.7, color="#2b6cb0", label="真词内部对")
ax.hist(cross, bins=bins, alpha=0.7, color="#c53030", label="跨边界对")
ax.set_xlabel("凝固度 $\\log\\frac{N\\,c(ab)}{c(a)c(b)}$")
ax.set_ylabel("对数")
ax.set_title("内部对与边界对的可分性")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[1]
alphas = [r[0] for r in rows]
ax.plot(alphas, [r[3] for r in rows], "o-", color="#2b6cb0", label="候选数")
ax.plot(alphas, [r[4] for r in rows], "s-", color="#38a169", label="命中数")
ax.set_xlabel("凝固度阈值 $\\alpha$")
ax.set_ylabel("个数")
ax.set_title("阈值越高，候选越少越准")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[2]
ax.plot([r[0] for r in rows], [r[5] for r in rows], "o-", color="#c53030", label="精确率")
ax.plot([r[0] for r in rows], [r[6] for r in rows], "s-", color="#2b6cb0", label="召回率")
ax.plot([r[0] for r in rows], [r[7] for r in rows], "^-", color="#38a169", label="F1")
ax.set_xlabel("凝固度阈值 $\\alpha$")
ax.set_ylabel("分数")
ax.set_ylim(0, 1.05)
ax.set_title("凝固度阈值上的 P/R/F1")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_02_seg_new_word.png"), dpi=150,
            bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_02_seg_new_word.png")
