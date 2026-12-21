# -*- coding: utf-8 -*-
"""
基于双向 GRU 和语言模型的视角情感分析
（苏剑林 https://spaces.ac.cn/archives/4118）

一句话里可以有多个评价对象（视角），每个对象各有自己的情感：
"我喜欢本田，但讨厌丰田" 整句既不是纯正面也不是纯负面。

脚本用 numpy 做前向（不训练参数），在同一批合成数据上比较四种读法：

  A) 整句单标签：所有 token 的隐状态平均池化，再投到情感轴；
  B) 对象级 + 全句候选：以对象为 query 做双线性注意力，但不切段；
  C) 对象级 + 按对象切段：候选词限制在该对象所在的小句内；
  D) C 的打分 + 语言模型先验：用"正/负两类"的 bigram LM 算似然比，
     按 log p(clause|正) - log p(clause|负) 作为先验项加权。

D 对应生成式写法 p(对象,情感,词序列) = p(对象)p(情感|对象)p(词序列|对象,情感)：
BiGRU 给 p(情感|对象)，LM 给 p(词序列|对象,情感)。

运行：python ch03_bigru_aspect_sentiment.py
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

rng = np.random.default_rng(4118)
out_dir = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 1. 合成数据：每个小句 = 一个对象 + 一个情感词 + 填充词
# ----------------------------------------------------------------------
ASPECTS = ["本田", "丰田", "奥迪", "宝马", "奔驰", "大众", "日产", "福特"]
POS = ["喜欢", "满意", "推荐", "称赞", "信赖", "夸赞"]
NEG = ["讨厌", "失望", "抱怨", "嫌弃", "质疑", "吐槽"]
FILLERS = ["我", "朋友", "车主", "销售员", "今天", "最近", "觉得", "但是",
           "而且", "这", "那", "的", "车", "开", "起来", "真的", "很", "也", "都"]
PUNCT = ["，", "。"]

WORDS = ASPECTS + POS + NEG + FILLERS + PUNCT
V = len(WORDS)
IDX = {w: i for i, w in enumerate(WORDS)}
POS_IDS = set(IDX[w] for w in POS)
NEG_IDS = set(IDX[w] for w in NEG)


def make_clause(aspect, polarity):
    """小句模板：情感词与对象之间只隔 0~2 个填充词。"""
    sent = str(rng.choice(POS if polarity > 0 else NEG))
    opener = str(rng.choice(FILLERS))
    pattern = rng.integers(0, 4)
    if pattern == 0:
        toks = [opener, sent, aspect]
    elif pattern == 1:
        toks = [aspect, opener, sent]
    elif pattern == 2:
        toks = [opener, aspect, sent]
    else:
        toks = [aspect, sent]
    return toks


def make_sentence():
    """返回 (tokens, [(对象位置, 极性, 段起点, 段终点), ...])。"""
    n_clause = 2 if rng.random() < 0.62 else 1
    aspects = list(rng.choice(ASPECTS, size=n_clause, replace=False))
    toks, spans = [], []
    for k, a in enumerate(aspects):
        pol = 1 if rng.random() < 0.5 else -1
        if k > 0:
            toks.append("，")
        clause = make_clause(a, pol)
        start = len(toks)
        toks.extend(clause)
        spans.append((start + clause.index(a), pol, start, start + len(clause)))
    toks.append("。")
    return toks, spans


N_SENT = 600
DATA = [make_sentence() for _ in range(N_SENT)]
N_TRAIN = 480                       # 前 480 句用来估计语言模型，后 120 句评估
TRAIN, TEST = DATA[:N_TRAIN], DATA[N_TRAIN:]

n_two = sum(1 for _, s in DATA if len(s) == 2)
n_conf = sum(1 for _, s in DATA if len(s) == 2 and s[0][1] * s[1][1] < 0)
n_asp = sum(len(s) for _, s in DATA)
print("=== 合成数据 ===")
print("句子 %d 句（双视角 %d 句，其中冲突句 %d 句），视角总数 %d；训练/测试 = %d/%d"
      % (N_SENT, n_two, n_conf, n_asp, len(TRAIN), len(TEST)))

# ----------------------------------------------------------------------
# 2. 词向量与简化 BiGRU（numpy 前向，参数随机初始化，不训练）
# ----------------------------------------------------------------------
D = 16
H = 16
u = np.zeros(D); u[0] = 1.0          # 情感轴
a = np.zeros(D); a[1] = 1.0          # 对象轴

E = rng.normal(0, 0.30, size=(V, D))
for w in POS:
    E[IDX[w]] += 2.2 * u
for w in NEG:
    E[IDX[w]] -= 2.2 * u
for w in ASPECTS:
    E[IDX[w]] += 1.6 * a


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def gru_params():
    Wz = rng.normal(0, 0.10, (D, H)); Uz = rng.normal(0, 0.10, (H, H))
    Wr = rng.normal(0, 0.10, (D, H)); Ur = rng.normal(0, 0.10, (H, H))
    Wn = 0.8 * np.eye(D, H) + rng.normal(0, 0.08, (D, H))
    Un = rng.normal(0, 0.08, (H, H))
    bz = np.full(H, 0.2); br = np.full(H, 0.0); bn = np.zeros(H)
    return Wz, Uz, bz, Wr, Ur, br, Wn, Un, bn


PAR = gru_params()


def gru_forward(X, par):
    """单向 GRU：z 更新门、r 重置门、n 候选状态。"""
    Wz, Uz, bz, Wr, Ur, br, Wn, Un, bn = par
    L = len(X)
    h = np.zeros(H)
    out = np.zeros((L, H))
    for t in range(L):
        z = sigmoid(X[t] @ Wz + h @ Uz + bz)
        r = sigmoid(X[t] @ Wr + h @ Ur + br)
        n = np.tanh(X[t] @ Wn + (r * h) @ Un + bn)
        h = (1 - z) * h + z * n
        out[t] = h
    return out


def bigru_encode(ids):
    X = E[ids]
    hf = gru_forward(X, PAR)                 # 从左到右
    hb = gru_forward(X[::-1], PAR)[::-1]     # 从右到左再翻回对齐
    return 0.5 * (hf + hb) + X               # 残差：保留 token 自身身份


def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


# ----------------------------------------------------------------------
# 3. 正/负两类的 bigram 语言模型（加 alpha 平滑）
# ----------------------------------------------------------------------
ALPHA = 0.1
START, END = "<s>", "</s>"
VOCAB = len(WORDS) + 2
LM = {+1: {}, -1: {}}          # LM[label][(prev, cur)] = 计数
for toks, spans in TRAIN:
    for p, y, lo, hi in spans:
        clause = toks[lo:hi]
        prev = START
        for w in clause + [END]:
            LM[y][(prev, w)] = LM[y].get((prev, w), 0) + 1
            prev = w


def lm_logp(label, clause):
    """log p(clause | label) 的每 token 平均，bigram + 加 alpha 平滑。"""
    prev = START
    s = 0.0
    for w in clause + [END]:
        c = LM[label].get((prev, w), 0)
        c_prev = sum(LM[label].get((prev, x), 0) for x in set(
            [k[1] for k in LM[label] if k[0] == prev] + [w]))
        s += np.log((c + ALPHA) / (c_prev + ALPHA * VOCAB))
        prev = w
    return s / (len(clause) + 1)


def llr(toks, lo, hi):
    """对数似然比：正类比负类更可能给出这个段多少。"""
    clause = toks[lo:hi]
    return lm_logp(+1, clause) - lm_logp(-1, clause)


# ----------------------------------------------------------------------
# 4. 打分函数
# ----------------------------------------------------------------------
M = np.outer(a, u)      # 对象轴 -> 情感轴的双线性匹配矩阵
BETA = 6.0              # 情感匹配温度
GAMMA = 0.8             # 距离衰减
WINDOW = 8              # B 的全句窗口（足够大，会跨小句）


def pair_scores(toks, ids, spans, Hseq, mode):
    """对每个视角返回 (打分, 注意力分布, 峰值位置)。"""
    out = []
    L = len(ids)
    for p, _, seg_lo, seg_hi in spans:
        q = Hseq[p]
        match = Hseq @ (M.T @ q) / np.sqrt(D)      # = (a·q)(u·h_t)/sqrt(d)
        rel = np.abs(np.arange(L) - p)
        logits = BETA * np.abs(match) - GAMMA * rel  # 正负情感都要被"看见"
        if mode == "B":
            logits[rel > WINDOW] = -1e9
        else:                                       # C/D：只在段内配对
            outside = (np.arange(L) < seg_lo) | (np.arange(L) >= seg_hi)
            logits[outside] = -1e9
        logits[p] = -1e9                            # 对象自己不是情感词
        alpha = softmax(logits)
        out.append((float(alpha @ (Hseq @ u)), alpha, int(np.argmax(alpha))))
    return out


def sent_score(Hseq):
    return float(np.mean(Hseq, axis=0) @ u)


# ----------------------------------------------------------------------
# 5. 评估（只在测试句上算准确率）
# ----------------------------------------------------------------------
rows = {"A": [], "B": [], "C": [], "LM": [], "C+LM": []}
hit = 0
n_view = 0
LAM = 0.5

for toks, spans in TEST:
    ids = [IDX[w] for w in toks]
    Hseq = bigru_encode(ids)

    # A：整句一个标签（以首个视角的极性作为"参考答案"）
    ss = sent_score(Hseq)
    conflict = len(spans) == 2 and spans[0][1] * spans[1][1] < 0
    rows["A"].append((ss, spans[0][1], conflict))

    resB = pair_scores(toks, ids, spans, Hseq, "B")
    resC = pair_scores(toks, ids, spans, Hseq, "C")
    for (p, y, lo, hi), (sB, _, _), (sC, alpha, top) in zip(spans, resB, resC):
        n_view += 1
        rows["B"].append((sB, y))
        rows["C"].append((sC, y))
        g = llr(toks, lo, hi)
        rows["LM"].append((g, y))
        rows["C+LM"].append((sC + LAM * g, y))
        if (y > 0 and ids[top] in POS_IDS) or (y < 0 and ids[top] in NEG_IDS):
            hit += 1


def acc(key):
    return float(np.mean([(1 if s > 0 else -1) == y for s, y, *_ in rows[key]]))


acc_A = acc("A")
acc_A_same = float(np.mean([(1 if s > 0 else -1) == y
                            for s, y, c in rows["A"] if not c]))
acc_A_conf = float(np.mean([(1 if s > 0 else -1) == y
                            for s, y, c in rows["A"] if c]))

print("\n=== 四种读法的准确率（测试集 %d 个视角）===" % n_view)
print("A 整句单标签：总体 %.4f（同极性句 %.4f，冲突句 %.4f）"
      % (acc_A, acc_A_same, acc_A_conf))
print("B 对象级 + 全句候选（窗口 %d）：%.4f" % (WINDOW, acc("B")))
print("C 对象级 + 按对象切段：%.4f，注意力命中情感词 %.4f"
      % (acc("C"), hit / n_view))
print("D C + LM 先验（lambda=%.1f）：%.4f" % (LAM, acc("C+LM")))
print("只用 LM 似然比：%.4f" % acc("LM"))
print("对象级 - 句子级 = %+.4f（%+.1f 个百分点）"
      % (acc("C") - acc_A, 100 * (acc("C") - acc_A)))
print("切段 vs 全句候选 B：%+.4f；再叠加 LM 先验：%+.4f"
      % (acc("C") - acc("B"), acc("C+LM") - acc("C")))

# lambda 扫描
print("\n=== lambda 扫描（C 的打分 + lambda * LM 似然比）===")
for lam in [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]:
    a_lam = float(np.mean([(1 if s + lam * g > 0 else -1) == y
                           for (s, y), (g, _) in zip(rows["C"], rows["LM"])]))
    print("lambda=%.2f：视角级准确率 %.4f" % (lam, a_lam))

# 段长分组：短段是不是更依赖先验
len_stat = {1: [], 2: [], 3: []}
for toks, spans in TEST:
    ids = [IDX[w] for w in toks]
    Hseq = bigru_encode(ids)
    resC = pair_scores(toks, ids, spans, Hseq, "C")
    for (p, y, lo, hi), (sC, _, _) in zip(spans, resC):
        n = hi - lo
        len_stat[min(n, 3)].append((sC, llr(toks, lo, hi), y))
print("\n=== 段长分组（段长 1/2/>=3）===")
for n in (1, 2, 3):
    if len_stat[n]:
        a0 = np.mean([(1 if s > 0 else -1) == y for s, g, y in len_stat[n]])
        a1 = np.mean([(1 if s + LAM * g > 0 else -1) == y for s, g, y in len_stat[n]])
        print("段长 %s：样本 %d，C 准确率 %.4f，加 LM 后 %.4f"
              % ("1" if n == 1 else ("2" if n == 2 else ">=3"),
                 len(len_stat[n]), a0, a1))

# 损失
def bce(score, y):
    return -np.log(sigmoid(y * score) + 1e-12)


L_sent = np.mean([bce(s, y) for s, y, _ in rows["A"]])
L_asp = np.mean([bce(s, y) for s, y in rows["C"]])
L_mix = np.mean([bce(s + LAM * g, y) for (s, y), (g, _) in zip(rows["C"], rows["LM"])])
print("\n=== 损失（sigmoid 交叉熵，越小越好）===")
print("整句 %.4f，对象级 %.4f，对象级+LM %.4f" % (L_sent, L_asp, L_mix))

# 找一个双视角且方向相反的例句
example = None
for toks, spans in TEST:
    if len(spans) == 2 and spans[0][1] * spans[1][1] < 0:
        ids = [IDX[w] for w in toks]
        Hseq = bigru_encode(ids)
        res = pair_scores(toks, ids, spans, Hseq, "C")
        if all((1 if s > 0 else -1) == y for (_, y, _, _), (s, _, _) in zip(spans, res)):
            example = (toks, spans, res, Hseq)
            break
toks, spans, res, Hseq = example
print("\n=== 例句 ===")
print("".join(toks))
print("整句打分 %+.4f：一个数无法同时表达两个方向" % sent_score(Hseq))
for (p, y, lo, hi), (s, alpha, top) in zip(spans, res):
    print("  视角《%s》参考 %+d｜段内打分 %+.4f｜注意力峰值《%s》｜段 LM 似然比 %+.4f"
          % (toks[p], y, s, toks[top], llr(toks, lo, hi)))

n_par = 2 * 3 * (D * H + H * H + H) + V * D
print("\n=== 参数量 ===")
print("单向 GRU %d，双向 %d，词向量表 %d，合计 %d"
      % (3 * (D * H + H * H + H), 2 * 3 * (D * H + H * H + H), V * D, n_par))

# ----------------------------------------------------------------------
# 6. 图
# ----------------------------------------------------------------------
fig = plt.figure(figsize=(15, 4.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.0, 1.0])

# 图 1：例句的"对象 -> token"注意力
ax = fig.add_subplot(gs[0])
Amat = np.vstack([alpha for _, alpha, _ in res])
im = ax.imshow(Amat, cmap="YlOrRd", aspect="auto")
ax.set_xticks(range(len(toks)))
ax.set_xticklabels(toks, rotation=60, fontsize=8)
ax.set_yticks(range(len(spans)))
ax.set_yticklabels(["视角：%s" % toks[p] for p, _, _, _ in spans], fontsize=9)
for i in range(Amat.shape[0]):
    j = int(np.argmax(Amat[i]))
    ax.text(j, i, "*", ha="center", va="center", fontsize=14, color="#1f4e79")
ax.set_title("对象作为 query：注意力落在本段情感词上")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

# 图 2：四种读法的准确率
ax = fig.add_subplot(gs[1])
names = ["A 整句\n(同极性)", "A 整句\n(冲突句)", "B 全句候选", "C 切段", "D C+LM"]
vals = [acc_A_same, acc_A_conf, acc("B"), acc("C"), acc("C+LM")]
colors = ["#C44E52", "#E19C9E", "#DD8452", "#4C72B0", "#55A868"]
bars = ax.bar(names, vals, color=colors)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.02, "%.3f" % v,
            ha="center", fontsize=8)
ax.set_ylim(0, 1.15)
ax.set_ylabel("准确率")
ax.set_title("冲突句：一个符号只能猜一半")
ax.grid(alpha=0.3, axis="y")

# 图 3：对象级打分分布
ax = fig.add_subplot(gs[2])
pos_s = [s for s, y in rows["C"] if y > 0]
neg_s = [s for s, y in rows["C"] if y < 0]
bins = np.linspace(min(pos_s + neg_s), max(pos_s + neg_s), 31)
ax.hist(pos_s, bins=bins, alpha=0.65, color="#55A868", label="真实正面")
ax.hist(neg_s, bins=bins, alpha=0.65, color="#C44E52", label="真实负面")
ax.axvline(0, color="#333333", ls="--", lw=1)
ax.set_xlabel("对象级打分 $\\langle h,u\\rangle$")
ax.set_ylabel("视角数")
ax.set_title("切段后正负分离：C %.3f / D %.3f" % (acc("C"), acc("C+LM")))
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_03_bigru_aspect_sentiment.png"),
            dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_03_bigru_aspect_sentiment.png")
