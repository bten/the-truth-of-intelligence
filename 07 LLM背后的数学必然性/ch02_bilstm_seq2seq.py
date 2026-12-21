# -*- coding: utf-8 -*-
"""
双向 LSTM 的 seq2seq 字标注：为什么"对齐"比"生成"更重要
（苏剑林《【中文分词系列】 4. 基于双向LSTM的seq2seq字标注》 https://spaces.ac.cn/archives/3924）

脚本不依赖任何深度学习框架，用 numpy 手写一个双向 LSTM，只把三件事数值化：
  1. "对齐"标注的输出长度恒等于输入长度 n，可选输出被标签语法压到 2^n；
     而生成式 seq2seq 的输出长度不定，候选空间是 V^m；
  2. 双向 LSTM 的每个位置都吃到整句信息（改一个字，所有位置的隐状态都变），
     单向 LSTM 只有后半段会变——"句子各字平权"要求双向；
  3. 等概率转移矩阵只起约束作用（贡献常数 log 0.5），把非法路径全部剪掉。

权重是手工/随机模拟的，重点在结构，不在精度。

运行：python ch02_bilstm_seq2seq.py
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
rng = np.random.RandomState(3924)

# ----------------------------------------------------------------------
# 1. 小规模标注语料（用来给出"字-标签"的发射先验）
# ----------------------------------------------------------------------
GOLD = [
    ["科学", "空间", "的", "博主", "研究", "中文", "分词"],
    ["词典", "分词", "的", "效率", "很", "高"],
    ["我们", "用", "动态", "规划", "求", "最大", "概率", "路径"],
    ["双向", "长短期", "记忆", "网络", "输出", "整句", "标注"],
    ["新词", "发现", "需要", "凝固度", "和", "自由度"],
    ["情感", "分类", "直接", "以", "字符", "作为", "输入"],
    ["前缀树", "把", "词典", "组织", "成", "自动机"],
    ["这个", "系统", "只", "需要", "一个", "词典"],
    ["字符", "的", "标注", "有", "四种", "标签"],
    ["概率", "模型", "把", "切分", "变成", "路径", "搜索"],
]

SENTS = ["".join(s) for s in GOLD]
NCHAR = len(set("".join(SENTS)))
CHARS = sorted(set("".join(SENTS)))
CID = {c: i for i, c in enumerate(CHARS)}


def tags_of(words):
    out = []
    for w in words:
        if len(w) == 1:
            out.append("s")
        else:
            out.append("b" + "m" * (len(w) - 2) + "e")
    return "".join(out)


TAGS = "sbme"
TID = {t: i for i, t in enumerate(TAGS)}

# ----------------------------------------------------------------------
# 2. 双向 LSTM（numpy 手写，权重随机）
# ----------------------------------------------------------------------
d, h = 8, 8                       # 字向量维度、单向隐层维度
Wx = rng.randn(d, 4 * h) * 0.5
Wh = rng.randn(h, 4 * h) * 0.5
bias = np.zeros(4 * h)
Emb = rng.randn(len(CHARS), d) * 0.5


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def lstm_seq(X):
    """单向 LSTM，返回 (n, h)。"""
    n = X.shape[0]
    H = np.zeros((n, h))
    prev, cell = np.zeros(h), np.zeros(h)
    for t in range(n):
        z = X[t] @ Wx + prev @ Wh + bias
        i, f, o, g = (sigmoid(z[:h]), sigmoid(z[h:2 * h]),
                      sigmoid(z[2 * h:3 * h]), np.tanh(z[3 * h:]))
        cell = f * cell + i * g
        prev = o * np.tanh(cell)
        H[t] = prev
    return H


def bilstm(s):
    X = Emb[[CID[c] for c in s]]
    Hf = lstm_seq(X)
    Hb = lstm_seq(X[::-1])[::-1]
    return Hf + Hb, Hf, Hb          # merge_mode='sum'，与原文一致


Wo = rng.randn(h, 4) * 0.5
bo = np.zeros(4)

# ----------------------------------------------------------------------
# 3. 发射表：字-标签计数（手工先验，等价于 HMM 的发射项）
# ----------------------------------------------------------------------
emit = {c: np.zeros(4) for c in CHARS}
for words in GOLD:
    tg = tags_of(words)
    for c, t in zip("".join(words), tg):
        emit[c][TID[t]] += 1.0

tab_logit = np.zeros((len(CHARS), 4))
for c in CHARS:
    tab_logit[CID[c]] = np.log((emit[c] + 1.0) / (emit[c].sum() + 4.0) * 4.0)


def tag_logits(s):
    """双向 LSTM 的上下文特征 + 字-标签先验，拼成逐位置 logits。"""
    H, _, _ = bilstm(s)
    return tab_logit[[CID[c] for c in s]] + 0.5 * (H @ Wo + bo)


# ----------------------------------------------------------------------
# 4. 解码：独立 argmax vs 受约束的 Viterbi
# ----------------------------------------------------------------------
LEGAL = {"ss", "sb", "bm", "be", "mm", "me", "es", "eb"}
START = {"s", "b"}


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def decode_indep(s):
    lg = tag_logits(s)
    return "".join(TAGS[i] for i in lg.argmax(1))


def viterbi(s, trans_log=math.log(0.5)):
    """等概率转移：合法边记 log0.5，非法边 -inf。约束之外不携带信息。"""
    lg = tag_logits(s)
    n = len(s)
    dp = {t: (-1e18, "") for t in TAGS}
    for t in TAGS:
        if t in START:
            dp[t] = (lg[0][TID[t]], t)
    for i in range(1, n):
        nd = {}
        for b in TAGS:
            best, arg = -1e18, ""
            for a in TAGS:
                if a + b not in LEGAL or dp[a][0] <= -1e17:
                    continue
                sc = dp[a][0] + trans_log + lg[i][TID[b]]
                if sc > best:
                    best, arg = sc, dp[a][1] + b
            nd[b] = (best, arg)
        dp = nd
    t = max(dp, key=lambda x: dp[x][0])
    return dp[t][1]


def to_words(s, tg):
    words = [s[0]]
    for i in range(1, len(s)):
        if tg[i] in "sb":
            words.append(s[i])
        else:
            words[-1] += s[i]
    return words


def prf(gold, pred):
    from collections import Counter
    g, p = Counter(gold), Counter(pred)
    hit = sum((g & p).values())
    prec, rec = hit / max(1, sum(p.values())), hit / max(1, sum(g.values()))
    return 2 * prec * rec / max(1e-9, prec + rec)


illegal_i = illegal_v = tot_edges = 0
F_i, F_v = [], []
for words, s in zip(GOLD, SENTS):
    ti, tv = decode_indep(s), viterbi(s)
    for a, b in zip(tv[:-1], tv[1:]):
        assert a + b in LEGAL
    tot_edges += len(s) - 1
    illegal_i += sum(1 for a, b in zip(ti[:-1], ti[1:]) if a + b not in LEGAL)
    illegal_v += sum(1 for a, b in zip(tv[:-1], tv[1:]) if a + b not in LEGAL)
    F_i.append(prf(words, to_words(s, ti)))
    F_v.append(prf(words, to_words(s, tv)))

print("=== 语料与模型 ===")
print("标注句 %d 条，总字数 %d，不同字 %d，标签 %d 种"
      % (len(SENTS), sum(len(s) for s in SENTS), len(CHARS), len(TAGS)))
p_lstm = 8 * ((d + h) * h + h) + len(CHARS) * d + (h * 4 + 4)
print("参数量（双向 LSTM + 字向量 + 输出）：%d" % p_lstm)

print("\n=== 独立 argmax vs Viterbi（等概率转移）===")
print("非法转移率：独立 %.4f，Viterbi %.4f（共 %d 条相邻边）"
      % (illegal_i / tot_edges, illegal_v / tot_edges, tot_edges))
print("词级 F1：独立 %.4f，Viterbi %.4f，提升 %.4f"
      % (np.mean(F_i), np.mean(F_v), np.mean(F_v) - np.mean(F_i)))

print("\n=== 对齐标注 vs 生成式 seq2seq 的候选空间 ===")
for n in [8, 10, 12, 16, 20]:
    seg = 2 ** (n - 1)
    print("n=%2d：全部标签组合 4^n=%.3e，合法标签序列 2^n=%d，切分方案 2^(n-1)=%d"
          % (n, 4.0 ** n, 2 ** n, seg))
V, m = 5000, 10
print("生成式：词表 V=%d、输出长 m=%d，候选序列 V^m=%.3e" % (V, m, float(V) ** m))
print("生成式/对齐 的候选比：%.3e" % ((float(V) ** m) / (2 ** m)))

print("\n=== 解码成本（n=m=10）===")
print("对齐标注：Viterbi 每步 %d 条转移，共 %d 次加法" % (16, 10 * 16))
print("生成式：beam=10 时 %d 次打分；每步一次解码器前向（4dh+4hh+h=%d 次乘加）"
      % (10 * 10 * V, 4 * d * h + 4 * h * h + h))

# ----------------------------------------------------------------------
# 5. 双向 vs 单向：改一个字，影响哪些位置
# ----------------------------------------------------------------------
probe = "科学空间的分词"
j = 3
X0 = Emb[[CID[c] for c in probe]]
H0f = lstm_seq(X0)
H0b = (lstm_seq(X0[::-1])[::-1])
X1 = X0.copy()
X1[j] = Emb[CID["词"]]
H1f = lstm_seq(X1)
H1b = (lstm_seq(X1[::-1])[::-1])
df = np.linalg.norm(H1f - H0f, axis=1)
db = np.linalg.norm((H1f + H1b) - (H0f + H0b), axis=1)

print("\n=== 改第 %d 个字的影响（%s）===" % (j, probe))
print("单向 LSTM：位置 0..%d 的最大变化 %.3e，位置 %d..%d 的最大变化 %.3e"
      % (j - 1, df[:j].max(), j, len(probe) - 1, df[j:].max()))
print("双向 LSTM：位置 0..%d 的最大变化 %.4f，位置 %d..%d 的最大变化 %.4f"
      % (j - 1, db[:j].max(), j, len(probe) - 1, db[j:].max()))
print("双向把'未来'信息带回左侧：左侧平均变化 %.4f，单向为 %.3e"
      % (db[:j].mean(), df[:j].mean()))

# ----------------------------------------------------------------------
# 6. 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

ax = axes[0]
labels = ["全部标签\n$4^n$", "合法标签\n$2^n$", "切分方案\n$2^{n-1}$", "生成式\n$V^m$"]
vals = [4.0 ** 10, 2 ** 10, 2 ** 9, float(V) ** m]
ax.bar(labels, vals, color=["#a0aec0", "#2b6cb0", "#38a169", "#c53030"], width=0.6)
ax.set_yscale("log")
ax.set_ylabel("候选数（log）")
ax.set_title("$n=m=10$：对齐把空间压掉 30 个数量级")
for i, v in enumerate(vals):
    ax.text(i, v * 3, "%.1e" % v, ha="center", fontsize=8)
ax.grid(alpha=0.25, axis="y", which="both")

ax = axes[1]
pos = np.arange(len(probe))
w = 0.4
ax.bar(pos - w / 2, df, width=w, color="#a0aec0", label="单向 LSTM")
ax.bar(pos + w / 2, db, width=w, color="#2b6cb0", label="双向 LSTM")
ax.axvline(j, color="#c53030", ls="--", lw=1)
ax.set_xticks(pos)
ax.set_xticklabels(list(probe), fontsize=8)
ax.set_ylabel("隐状态变化量")
ax.set_title("改第 %d 字：双向全句都动，单向只动右侧" % j)
ax.legend(fontsize=8)
ax.grid(alpha=0.25, axis="y")

ax = axes[2]
s0 = SENTS[0]
lg = tag_logits(s0)
P = np.array([softmax(z) for z in lg])
im = ax.imshow(P.T, aspect="auto", cmap="Blues")
ax.set_yticks(range(4))
ax.set_yticklabels(list(TAGS))
ax.set_xticks(range(len(s0)))
ax.set_xticklabels(list(s0), fontsize=8)
ax.set_title("对齐标注：%d 个字 → %d 个标签" % (len(s0), len(s0)))
plt.colorbar(im, ax=ax, fraction=0.046)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_02_bilstm_seq2seq.png"), dpi=150,
            bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_02_bilstm_seq2seq.png")
