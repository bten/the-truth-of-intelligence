# -*- coding: utf-8 -*-
"""
AC 自动机与 HMM：词典分词的工程路线 vs 字标注的概率路线
（苏剑林《【中文分词系列】1. 基于AC自动机的快速分词》 https://spaces.ac.cn/archives/3908
  《【中文分词系列】3. 字标注法与HMM模型》 https://spaces.ac.cn/archives/3922）

三条路线在同一份合成语料上比拼：
  A. 正向最大匹配（FMM）：每步贪心取最长词典词；
  B. AC 自动机 + DAG 最大概率：一次扫描拿到所有匹配，再做 DP；
  C. HMM + Viterbi：不查词典，只学 P(字|标签) 与 P(标签|标签)。

同时把 AC 自动机的规模（节点数、失败指针）和扫描成本数值化：
它把"词典里有几个词"从复杂度里彻底消掉。

运行：python ch02_ac_hmm_seg.py
"""

import os
import math
from collections import defaultdict, Counter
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
rng = np.random.RandomState(3908)

# ----------------------------------------------------------------------
# 1. 词表与语料
# ----------------------------------------------------------------------
FUNC = ["的", "了", "是", "和", "在", "有", "不", "很", "也", "就"]
CONTENT = ["科学", "空间", "分词", "系统", "词典", "模型", "神经", "网络",
           "深度", "学习", "中文", "句子", "概率", "路径", "动态", "规划",
           "匹配", "语料", "训练", "标注", "序列", "字符", "算法", "效率",
           "速度", "准确", "召回", "数据", "结构", "双向", "对齐", "转移",
           "发射", "维特比", "前缀", "自动机", "扫描", "文本", "情感", "分类",
           "输入", "输出", "向量", "维度", "参数", "中国", "中国人", "人民",
           "银行", "研究", "研究生", "生命", "起源", "学院", "科学院"]
VOCAB = FUNC + CONTENT
# 故意让"研究/研究生""中国/中国人""科学/科学院"重叠，用来制造最长匹配的错误
wfreq = {}
for i, w in enumerate(FUNC):
    wfreq[w] = 5000 - 300 * i
for i, w in enumerate(CONTENT):
    wfreq[w] = max(25, int(1100 / (i + 1) ** 0.7))
wfreq.update({"研究": 1000, "研究生": 300, "中国": 1800, "中国人": 260,
              "人民": 1200, "银行": 800, "生命": 500, "起源": 320,
              "科学": 900, "科学院": 240, "学院": 620})
total_f = sum(wfreq.values())
WORDS = list(wfreq)
PROB = np.array([wfreq[w] for w in WORDS], dtype=float)
PROB /= PROB.sum()

# 留出低频词作为 OOV：它们不在词典里，但会出现在测试句中
HELD_OUT = {"维特比", "自动机", "前缀", "双向", "对齐", "召回", "发射"}
DICT_WORDS = [w for w in WORDS if w not in HELD_OUT]

TRAPS = [["研究", "生命", "的", "起源"],
         ["中国", "人民", "银行", "的", "数据"],
         ["科学", "学院", "的", "研究生"]]


def make_sentence():
    if rng.rand() < 0.3:
        s = list(TRAPS[rng.randint(len(TRAPS))])
        s.insert(rng.randint(len(s)), "和")
        return s
    m = rng.randint(5, 12)
    return [WORDS[i] for i in rng.choice(len(WORDS), size=m, p=PROB)]


train = [make_sentence() for _ in range(400)]
test = [make_sentence() for _ in range(500)]


def tags_of(words):
    out = []
    for w in words:
        if len(w) == 1:
            out.append("s")
        else:
            out.append("b" + "m" * (len(w) - 2) + "e")
    return "".join(out)


# ----------------------------------------------------------------------
# 2. AC 自动机
# ----------------------------------------------------------------------
class ACAutomaton:
    def __init__(self):
        self.next = [{}]
        self.fail = [0]
        self.out = [[]]

    def add(self, word):
        node = 0
        for ch in word:
            if ch not in self.next[node]:
                self.next[node][ch] = len(self.next)
                self.next.append({})
                self.fail.append(0)
                self.out.append([])
            node = self.next[node][ch]
        self.out[node].append(word)

    def build(self):
        from collections import deque
        q = deque()
        for ch, v in self.next[0].items():
            self.fail[v] = 0
            q.append(v)
        while q:
            u = q.popleft()
            for ch, v in self.next[u].items():
                f = self.fail[u]
                while f and ch not in self.next[f]:
                    f = self.fail[f]
                self.fail[v] = self.next[f].get(ch, 0)
                self.out[v].extend(self.out[self.fail[v]])
                q.append(v)

    def scan(self, s):
        """返回 (end_pos, word) 的全部匹配，O(n + 匹配数)。"""
        res, node = [], 0
        for i, ch in enumerate(s):
            while node and ch not in self.next[node]:
                node = self.fail[node]
            node = self.next[node].get(ch, 0)
            for w in self.out[node]:
                res.append((i + 1, w))
        return res


ac = ACAutomaton()
for w in DICT_WORDS:
    ac.add(w)
ac.build()
print("=== AC 自动机 ===")
print("词典词数 %d，trie 节点 %d，非空转移 %d，失败指针 %d"
      % (len(DICT_WORDS), len(ac.next), sum(len(x) for x in ac.next),
         len(ac.fail) - 1))

# ----------------------------------------------------------------------
# 3. 三种分词器
# ----------------------------------------------------------------------
logp = {w: math.log(wfreq[w] / total_f) for w in DICT_WORDS}
UNK = math.log(1e-10)


def fmm(s):
    """正向最大匹配。"""
    words, i, n = [], 0, len(s)
    maxlen = max(len(w) for w in DICT_WORDS)
    while i < n:
        for L in range(min(maxlen, n - i), 0, -1):
            if s[i:i + L] in logp:
                words.append(s[i:i + L])
                i += L
                break
        else:
            words.append(s[i])
            i += 1
    return words


def ac_dp(s):
    """AC 自动机拿全部匹配，再在 DAG 上做最大概率 DP。"""
    n = len(s)
    starts = defaultdict(list)
    for end, w in ac.scan(s):
        starts[end - len(w)].append((end, w))
    best = [(-1e18, None)] * (n + 1)
    best[0] = (0.0, None)
    for i in range(n):
        if best[i][0] <= -1e17:
            continue
        for end, w in starts[i]:
            sc = best[i][0] + logp[w]
            if sc > best[end][0]:
                best[end] = (sc, (i, w))
        sc = best[i][0] + UNK
        if sc > best[i + 1][0]:
            best[i + 1] = (sc, (i, s[i]))
    words, k = [], n
    while k > 0:
        i, w = best[k][1]
        words.append(w)
        k = i
    return list(reversed(words))


# HMM：从训练语料的 gold 标签计数
emis = {t: Counter() for t in "sbme"}
trans = {t: Counter() for t in "sbme"}
for sent in train:
    tg = tags_of(sent)
    for ch, t in zip("".join(sent), tg):
        emis[t][ch] += 1
    trans["s"].update([tg[0]])
    for a, b in zip(tg[:-1], tg[1:]):
        trans[a][b] += 1

CHARS = sorted({c for s in train for w in s for c in w})
V = len(CHARS) + 1
alpha = 1.0
log_emit = {}
for t in "sbme":
    tot = sum(emis[t].values()) + alpha * V
    log_emit[t] = {c: math.log((emis[t][c] + alpha) / tot) for c in CHARS}
    log_emit[t]["<unk>"] = math.log(alpha / tot)

LEGAL = {"ss", "sb", "bm", "be", "mm", "me", "es", "eb"}
log_trans = {}
for a in "sbme":
    succ = [b for b in "sbme" if a + b in LEGAL]
    tot = sum(trans[a][b] for b in succ) + alpha * len(succ)
    for b in "sbme":
        if b in succ:
            log_trans[a + b] = math.log((trans[a][b] + alpha) / tot)
        else:
            log_trans[a + b] = -1e9      # 非法转移直接禁掉，而不是给它一个概率

START = {"s": 0.0, "b": 0.0, "m": -1e9, "e": -1e9}


def hmm_cut(s):
    nodes = []
    for ch in s:
        nodes.append({t: log_emit[t].get(ch, log_emit[t]["<unk>"])
                      for t in "sbme"})
    dp = {t: START[t] + nodes[0][t] for t in "sbme"}
    back = []
    for i in range(1, len(nodes)):
        nd, bp = {}, {}
        for b in "sbme":
            best, arg = -1e18, None
            for a in "sbme":
                sc = dp[a] + log_trans[a + b] + nodes[i][b]
                if sc > best:
                    best, arg = sc, a
            nd[b], bp[b] = best, arg
        back.append(bp)
        dp = nd
    t = max(dp, key=dp.get)
    path = [t]
    for bp in reversed(back):
        t = bp[t]
        path.append(t)
    path = "".join(reversed(path))
    words = [s[0]]
    for i in range(1, len(s)):
        if path[i] in "sb":
            words.append(s[i])
        else:
            words[-1] += s[i]
    return words


def prf(gold, pred):
    g, p = Counter(gold), Counter(pred)
    hit = sum((g & p).values())
    prec = hit / max(1, sum(p.values()))
    rec = hit / max(1, sum(g.values()))
    return prec, rec, 2 * prec * rec / max(1e-9, prec + rec)


def evaluate(fn):
    G, P = [], []
    for sent in test:
        G.extend(sent)
        P.extend(fn("".join(sent)))
    return prf(G, P)


res = {"FMM": evaluate(fmm), "AC+DP": evaluate(ac_dp), "HMM": evaluate(hmm_cut)}
gold_tokens = [w for s in test for w in s]
oov_rate = sum(1 for w in gold_tokens if w not in DICT_WORDS) / len(gold_tokens)

print("\n=== 三种分词器（测试句 %d，OOV 率 %.4f）==="
      % (len(test), oov_rate))
for k, (p, r, f) in res.items():
    print("%-6s：P=%.4f R=%.4f F1=%.4f" % (k, p, r, f))

# HMM 的非法转移率（独立 argmax vs Viterbi）
def indep_cut(s):
    tag = ""
    for ch in s:
        tag += max("sbme", key=lambda t: log_emit[t].get(ch, log_emit[t]["<unk>"]))
    words = [s[0]]
    for i in range(1, len(s)):
        if tag[i] in "sb":
            words.append(s[i])
        else:
            words[-1] += s[i]
    return words


def illegal_rate(fn):
    bad = tot = 0
    for sent in test:
        tg = tags_of(fn("".join(sent)))
        tot += len(tg) - 1
        bad += sum(1 for a, b in zip(tg[:-1], tg[1:]) if a + b not in log_trans)
    return bad / tot


def tag_accuracy(fn):
    hit = tot = 0
    for sent in test:
        gold = tags_of(sent)
        pred = tags_of(fn("".join(sent)))
        hit += sum(a == b for a, b in zip(gold, pred))
        tot += len(gold)
    return hit / tot


print("\n=== 独立 argmax 与 Viterbi 的差别 ===")
print("HMM 独立输出：F1=%.4f，标签准确率 %.4f，非法转移率 %.4f"
      % (evaluate(indep_cut)[2], tag_accuracy(indep_cut), illegal_rate(indep_cut)))
print("HMM Viterbi ：F1=%.4f，标签准确率 %.4f，非法转移率 %.4f"
      % (res["HMM"][2], tag_accuracy(hmm_cut), illegal_rate(hmm_cut)))
print("Viterbi 把标签准确率提高 %.4f"
      % (tag_accuracy(hmm_cut) - tag_accuracy(indep_cut)))


def end_invalid(fn):
    """句末停在 b/m 的句子比例：这种收尾本身就不合法。"""
    bad = 0
    for sent in test:
        bad += tags_of(fn("".join(sent)))[-1] in "bm"
    return bad / len(test)


print("句末停在 b/m 的比例：独立 %.4f，Viterbi %.4f"
      % (end_invalid(indep_cut), end_invalid(hmm_cut)))

# ----------------------------------------------------------------------
# 4. F1 随 OOV 率
# ----------------------------------------------------------------------
def make_sentence_with_oov(level):
    sent = make_sentence()
    if rng.rand() < level:
        sent[rng.randint(len(sent))] = list(HELD_OUT)[rng.randint(len(HELD_OUT))]
    return sent


levels = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
curves = {"FMM": [], "AC+DP": [], "HMM": []}
rates = []
for lv in levels:
    ts = [make_sentence_with_oov(lv) for _ in range(400)]
    G = [w for s in ts for w in s]
    rates.append(sum(1 for w in G if w not in DICT_WORDS) / len(G))
    for name, fn in [("FMM", fmm), ("AC+DP", ac_dp), ("HMM", hmm_cut)]:
        P = [w for s in ts for w in fn("".join(s))]
        curves[name].append(prf(G, P)[2])

print("\n=== F1 随 OOV 率 ===")
for i, (lv, rr) in enumerate(zip(levels, rates)):
    print("含 OOV 句 %.2f（实际 %.4f）：FMM %.4f，AC+DP %.4f，HMM %.4f"
          % (lv, rr, curves["FMM"][i], curves["AC+DP"][i], curves["HMM"][i]))

# ----------------------------------------------------------------------
# 5. 扫描成本
# ----------------------------------------------------------------------
n = 200
naive = n * len(DICT_WORDS) * np.mean([len(w) for w in DICT_WORDS])
ac_ops = n + 2.0 * n
print("\n=== 多模式匹配成本（句长 %d）===" % n)
print("逐词暴力：%.0f 次字符比较" % naive)
print("AC 扫描：约 %.0f 次状态转移（%.1f 倍）" % (ac_ops, naive / ac_ops))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

ax = axes[0]
names = list(res)
vals = [res[k][2] for k in names]
bars = ax.bar(names, vals, color=["#a0aec0", "#2b6cb0", "#38a169"], width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, "%.4f" % v,
            ha="center", fontsize=9)
ax.set_ylim(0, 1.05)
ax.set_ylabel("词级 F1")
ax.set_title("词典路线 vs 字标注路线")
ax.grid(alpha=0.25, axis="y")

ax = axes[1]
for k, c in zip(["FMM", "AC+DP", "HMM"],
                ["#a0aec0", "#2b6cb0", "#38a169"]):
    ax.plot(rates, curves[k], "o-", color=c, label=k)
ax.set_xlabel("OOV 率")
ax.set_ylabel("词级 F1")
ax.set_title("OOV 越高，字标注越占优")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[2]
ax.bar(["逐词暴力", "AC 扫描"], [naive, ac_ops],
       color=["#c53030", "#2b6cb0"], width=0.5)
ax.set_yscale("log")
ax.set_ylabel("操作数（log）")
ax.set_title("AC 把词典规模移出复杂度")
for i, v in enumerate([naive, ac_ops]):
    ax.text(i, v * 1.3, "%.0f" % v, ha="center", fontsize=9)
ax.grid(alpha=0.25, axis="y", which="both")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_02_ac_hmm.png"), dpi=150,
            bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_02_ac_hmm.png")
