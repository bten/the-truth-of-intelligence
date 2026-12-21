# -*- coding: utf-8 -*-
"""
轻便的深度学习分词系统 NNCWS：把"词典 + 模型"装进一个可执行文件
（苏剑林《轻便的深度学习分词系统：NNCWS v0.1》 https://spaces.ac.cn/archives/4114）

NNCWS 的结构其实只有两层：
  1. 前缀词典 + DAG + 最大概率路径（动态规划）——负责"见过的词"；
  2. 未登录字回退：对词典覆盖不到的连续片段，用一个带几何长度先验的
     未登录词节点整体切出——负责"没见过的词"。

这个脚本把两件事数值化：
  - 词典 DP 要枚举的路径是 2^n 量级，但 DP 只访问 n+1 个状态；
  - 词典再好也有 OOV，回退模型把它从"逐字切开"变成"整段成词"，
    分词 F1 的提升完全由 OOV 率决定。

运行：python ch02_nncws_system.py
"""

import os
import math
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
rng = np.random.RandomState(2016)

# ----------------------------------------------------------------------
# 1. 语料：带 gold 切分的句子模板
# ----------------------------------------------------------------------
GOLD = [
    "科学空间/的/博主/研究/中文/分词/和/深度学习/模型",
    "词典/分词/的/效率/很/高/但是/无法/识别/未登录词",
    "我们/用/动态规划/在/有向无环图/上/求/最大概率/路径",
    "双向/长短期记忆/网络/直接/输出/整句/的/标注/序列",
    "新词/发现/需要/凝固度/和/自由度/两个/判据",
    "情感/分类/可以/直接/以/字符/作为/输入",
    "前缀树/把/词典/组织/成/一个/自动机",
    "这个/系统/只/需要/一个/词典/和/少量/参数",
    "字符/的/标注/有/四种/标签",
    "概率/模型/把/切分/变成/路径/搜索",
    "训练/语料/的/规模/决定/了/召回率",
    "模型/的/参数/越少/越/容易/部署",
    "分词/是/文本/挖掘/的/第一步",
    "最大匹配/算法/的/速度/很/快/准确率/一般",
    "中文/的/词语/没有/空格/分隔",
]
GOLD = [s.split("/") for s in GOLD]

# 词典：语料中所有词，按 Zipf 赋频数；故意不放入跨词的长串
vocab = []
for s in GOLD:
    for w in s:
        if w not in vocab:
            vocab.append(w)
zipf = 1.0 / np.arange(1, len(vocab) + 1) ** 0.8
freq = np.maximum(1, np.round(zipf / zipf.sum() * 80000)).astype(int)
DICT = {w: int(f) for w, f in zip(vocab, freq)}
TOTAL = sum(DICT.values())
MAXLEN = max(len(w) for w in DICT)

trie = {}
for w in DICT:
    node = trie
    for ch in w:
        node = node.setdefault(ch, {})
    node["$"] = w


def dict_matches(s):
    """所有词典匹配 (start, end, word)：前缀树扫描，O(n * maxlen)。"""
    out = []
    for i in range(len(s)):
        node = trie
        for j in range(i, len(s)):
            if s[j] not in node:
                break
            node = node[s[j]]
            if "$" in node:
                out.append((i, j + 1, node["$"]))
    return out


# ----------------------------------------------------------------------
# 2. 词典 DP + 未登录字回退
# ----------------------------------------------------------------------
LOG_TOTAL = math.log(TOTAL)
OOV_P = 1e-6          # 未登录词的先验概率
Q = 0.4               # 几何长度先验 P(L) ∝ q^{L-1}(1-q)


def oov_score(length):
    return math.log(OOV_P) + (length - 1) * math.log(Q) + math.log(1 - Q)


def segment(s, fallback=True):
    """从左到右松弛：best[i] 定型后再从 i 出发松弛出边。"""
    n = len(s)
    from collections import defaultdict
    starts = defaultdict(list)
    covered = [False] * n
    for i, j, w in dict_matches(s):
        starts[i].append((j, w, "dict"))
        for k in range(i, j):
            covered[k] = True

    # 未被词典覆盖的极大连续片段，允许整段作为一个未登录词
    run_end = [0] * n
    i = 0
    while i < n:
        if covered[i]:
            i += 1
            continue
        j = i
        while j < n and not covered[j]:
            j += 1
        for k in range(i, j):
            run_end[k] = j
        i = j

    best = [(-1e18, None)] * (n + 1)
    best[0] = (0.0, None)
    for i in range(n):
        if best[i][0] <= -1e17:
            continue
        base = best[i][0]
        for j, w, kind in starts[i]:
            sc = base + math.log(DICT[w]) - LOG_TOTAL
            if sc > best[j][0]:
                best[j] = (sc, (i, w, kind))
        sc = base + math.log(1.0 / (TOTAL * 20))
        if sc > best[i + 1][0]:
            best[i + 1] = (sc, (i, s[i], "char"))
        if fallback and run_end[i] > i:
            for j in range(i + 2, run_end[i] + 1):
                sc = base + oov_score(j - i)
                if sc > best[j][0]:
                    best[j] = (sc, (i, s[i:j], "oov"))

    words, k = [], n
    while k > 0:
        i, w, kind = best[k][1]
        words.append((w, kind))
        k = i
    return list(reversed(words)), best[n][0]


def path_score(words):
    return sum(math.log(DICT[w]) - LOG_TOTAL for w in words if w in DICT)


# ----------------------------------------------------------------------
# 3. 测试集：按句子比例注入 OOV 人名
# ----------------------------------------------------------------------
OOV_WORDS = ["卡斯特罗", "魏则西", "云浮市", "雅尔塔", "索非亚", "李彦宏",
             "罗斯福", "托尔斯泰", "保加利亚", "珍珠港"]


def make_sentence(with_oov):
    g = list(GOLD[rng.randint(len(GOLD))])
    if with_oov:
        pos = rng.randint(len(g))
        g[pos] = OOV_WORDS[rng.randint(len(OOV_WORDS))]
        if rng.rand() < 0.2:          # 两个未登录词连写：整段长度先验会犯错
            g.insert(pos + 1, OOV_WORDS[rng.randint(len(OOV_WORDS))])
    return g


def prf(gold, pred):
    from collections import Counter
    g, p = Counter(gold), Counter(pred)
    hit = sum((g & p).values())
    prec = hit / max(1, sum(p.values()))
    rec = hit / max(1, sum(g.values()))
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return prec, rec, f1


def evaluate(fallback, test):
    G, P = [], []
    for gold in test:
        pred = [w for w, _ in segment("".join(gold), fallback=fallback)[0]]
        G.extend(gold)
        P.extend(pred)
    return prf(G, P)


test = [make_sentence(i < 200) for i in range(400)]
gold_tokens = [w for s in test for w in s]
oov_tokens = [w for w in gold_tokens if w not in DICT]
oov_rate = len(oov_tokens) / len(gold_tokens)

p0, r0, f0 = evaluate(False, test)
p1, r1, f1 = evaluate(True, test)

print("=== 词典与语料 ===")
print("词典词数 %d，总频数 %d，最长词 %d 字，前缀树节点 %d"
      % (len(DICT), TOTAL, MAXLEN, sum(len(w) for w in DICT)))
print("测试句 %d 条，gold 词 %d 个，OOV 率 %.4f（%d 个）"
      % (len(test), len(gold_tokens), oov_rate, len(oov_tokens)))

print("\n=== 词典 DP vs 词典 + 未登录回退 ===")
print("纯词典：P=%.4f R=%.4f F1=%.4f" % (p0, r0, f0))
print("加回退：P=%.4f R=%.4f F1=%.4f" % (p1, r1, f1))
print("F1 提升 %.4f；OOV 词 %d 个，回退整段切对 %d 个"
      % (f1 - f0, len(oov_tokens),
         sum(1 for g in test for w in g
             if w not in DICT and w in [x for x, _ in segment("".join(g))[0]])))

# 未登录词的长度先验
print("\n=== 未登录词的长度先验 ===")
for L in [1, 2, 3, 4]:
    print("L=%d：log p(OOV)=%.4f" % (L, oov_score(L)))

# ----------------------------------------------------------------------
# 4. 歧义句：两条路径的得分差
# ----------------------------------------------------------------------
print("\n=== 歧义裁决：结婚的和尚/未结婚 ===")
pathA = ["结婚", "的", "和尚", "未", "结婚", "的"]
pathB = ["结婚", "的", "和", "尚未", "结婚", "的"]
sA = path_score(pathA)
sB = path_score(pathB)
print("A 结婚/的/和尚/未/结婚/的：%.4f" % sA)
print("B 结婚/的/和/尚未/结婚/的：%.4f" % sB)
print("A 比 B 高 %.4f nats（似然比 %.2f 倍）" % (sA - sB, math.exp(sA - sB)))

# ----------------------------------------------------------------------
# 5. 计算量：暴力扫描 vs 前缀树 vs DP
# ----------------------------------------------------------------------
n = 200
brute = n * len(DICT) * np.mean([len(w) for w in DICT])
trie_ops = n * MAXLEN
print("\n=== 计算量（n=%d 的句子）===" % n)
print("暴力枚举：%.0f 次字符比较" % brute)
print("前缀树扫描：%.0f 次（%.1f 倍加速）" % (trie_ops, brute / trie_ops))
for L in [10, 20, 30]:
    print("n=%d：路径上界 2^n=%.0f，DP 只访问 %d 个状态"
          % (L, 2.0 ** L, L + 1))

# ----------------------------------------------------------------------
# 6. F1 随"含 OOV 句子的比例"变化
# ----------------------------------------------------------------------
levels = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
c0, c1, rates = [], [], []
for lv in levels:
    G, P0, P1 = [], [], []
    for _ in range(300):
        gold = make_sentence(rng.rand() < lv)
        s = "".join(gold)
        G.extend(gold)
        P0.extend([w for w, _ in segment(s, fallback=False)[0]])
        P1.extend([w for w, _ in segment(s, fallback=True)[0]])
    rates.append(sum(1 for w in G if w not in DICT) / len(G))
    c0.append(prf(G, P0)[2])
    c1.append(prf(G, P1)[2])

print("\n=== F1 随 OOV 率 ===")
for lv, rr, a, b in zip(levels, rates, c0, c1):
    print("含 OOV 句比例 %.2f（实际 OOV 率 %.4f）：纯词典 %.4f，加回退 %.4f，差 %+.4f"
          % (lv, rr, a, b, b - a))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

ax = axes[0]
labels = ["纯词典", "词典+回退"]
vals = [f0, f1]
bars = ax.bar(labels, vals, color=["#a0aec0", "#2b6cb0"], width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, "%.4f" % v,
            ha="center", fontsize=9)
ax.set_ylim(0, 1.08)
ax.set_ylabel("词级 F1")
ax.set_title("OOV 率 %.2f：回退救回整词" % oov_rate)
ax.grid(alpha=0.25, axis="y")

ax = axes[1]
ax.plot(rates, c0, "o-", color="#c53030", label="纯词典")
ax.plot(rates, c1, "s-", color="#2b6cb0", label="词典+回退")
ax.set_xlabel("实际 OOV 率")
ax.set_ylabel("词级 F1")
ax.set_title("回退收益随 OOV 率扩大")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[2]
ops = [brute, trie_ops, n + 1]
names = ["暴力枚举", "前缀树", "DP 状态"]
ax.bar(names, ops, color=["#c53030", "#2b6cb0", "#38a169"], width=0.55)
ax.set_yscale("log")
ax.set_ylabel("操作数（log）")
ax.set_title("n=200 的字典查找成本")
for i, v in enumerate(ops):
    ax.text(i, v * 1.3, "%.0f" % v, ha="center", fontsize=8)
ax.grid(alpha=0.25, axis="y", which="both")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_02_nncws.png"), dpi=150,
            bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_02_nncws.png")
