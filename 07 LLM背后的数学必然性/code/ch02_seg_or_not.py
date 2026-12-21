# -*- coding: utf-8 -*-
"""
分词 OR 不分词：情感分类的输入粒度之争
（苏剑林《文本情感分类（三）：分词 OR 不分词》 https://spaces.ac.cn/archives/3863）

在一个可控的小情感语料上比较三种输入：
  A. 先分词再词袋（word BoW，词表来自训练集）；
  B. 不分词，直接用字 + 字 bigram（char 1-2 gram）；
  C. 不分词，只用字（char 1-gram，对应原文的 one hot 思路）。
分类器统一用多项式朴素贝叶斯，重复 20 次随机划分，报均值与标准差。

重点是三组数字：表示维度、特征覆盖率、准确率。原文的结论是三者准确率相近，
这里给出"为什么相近"的定量解释：判别信息在字这一层已经基本齐全，
分词带来的增益被 OOV 与维度膨胀两边抵消。

运行：python ch02_seg_or_not.py
"""

import os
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
rng = np.random.RandomState(3863)

# ----------------------------------------------------------------------
# 1. 情感词表与语料生成
# ----------------------------------------------------------------------
POS = ["喜欢", "满意", "推荐", "精彩", "惊喜", "流畅", "干净", "耐用", "划算", "舒服"]
NEG = ["失望", "糟糕", "讨厌", "无聊", "卡顿", "嘈杂", "粗糙", "昂贵", "后悔", "差劲"]
NEU = ["这个", "产品", "服务", "昨天", "我们", "感觉", "真的", "非常", "有点",
       "而且", "但是", "屏幕", "电池", "客服", "物流", "价格", "外观", "包装"]
NEGATION = ["不", "没", "并不"]

# 留出 4 个情感词不进词典：它们只能以"字"的形式被看到，用来制造 OOV
HELD_OUT = {"划算", "舒服", "粗糙", "差劲"}
DICT = set(POS + NEG + NEU + NEGATION) - HELD_OUT
MAXLEN = max(len(w) for w in DICT)


def fmm(s):
    """正向最大匹配；未登录词只能被切成单字。"""
    words, i = [], 0
    while i < len(s):
        for L in range(min(MAXLEN, len(s) - i), 0, -1):
            if s[i:i + L] in DICT:
                words.append(s[i:i + L])
                i += L
                break
        else:
            words.append(s[i])
            i += 1
    return words


def make_doc():
    y = rng.randint(2)
    src = POS if y == 1 else NEG
    senti = [src[i] for i in rng.choice(len(src), size=rng.randint(2, 5))]
    if rng.rand() < 0.25:                    # 否定翻转：词袋模型天然看不出来
        k = rng.randint(len(senti))
        senti[k] = NEGATION[rng.randint(len(NEGATION))] + senti[k]
        y = 1 - y
    tokens = senti + [NEU[i] for i in rng.choice(len(NEU), size=rng.randint(3, 7))]
    order = rng.permutation(len(tokens))
    tokens = [tokens[i] for i in order]
    return "".join(tokens), y


N_DOC = 700
raw = [make_doc() for _ in range(N_DOC)]
texts = [r[0] for r in raw]
labels = np.array([r[1] for r in raw])
segs = [fmm(t) for t in texts]

print("=== 语料 ===")
print("文档 %d 篇（正 %d / 负 %d），平均字数 %.2f，平均词数 %.2f"
      % (N_DOC, int(labels.sum()), int((1 - labels).sum()),
         np.mean([len(t) for t in texts]), np.mean([len(s) for s in segs])))
print("词典外情感词 %d 个（%s），它们只能被切成单字"
      % (len(HELD_OUT), "/".join(sorted(HELD_OUT))))


# ----------------------------------------------------------------------
# 2. 三种表示
# ----------------------------------------------------------------------
def feat_word(seg, vocab):
    return {vocab[w] for w in seg if w in vocab}


def feat_char12(text):
    f = {"u" + c for c in text}
    f |= {"b" + text[i:i + 2] for i in range(len(text) - 1)}
    return f


def feat_char1(text):
    return {"u" + c for c in text}


def build_vocab(segs, idx):
    vocab = {}
    for i in idx:
        for w in segs[i]:
            if w not in vocab:
                vocab[w] = len(vocab)
    return vocab


def featurize(kind, segs, texts, vocab=None, idx=None):
    if kind == "word":
        if vocab is None:
            vocab = build_vocab(segs, idx)
        return [feat_word(segs[i], vocab) for i in range(len(segs))], vocab
    if kind == "char12":
        return [feat_char12(t) for t in texts], None
    return [feat_char1(t) for t in texts], None


# ----------------------------------------------------------------------
# 3. 朴素贝叶斯
# ----------------------------------------------------------------------
def fit_predict(feats, y, tr, te):
    vocab = {}
    for i in tr:
        for f in feats[i]:
            if f not in vocab:
                vocab[f] = len(vocab)
    V = len(vocab)
    cnt = np.ones((2, V))                    # Laplace
    prior = np.ones(2)
    for i in tr:
        prior[y[i]] += 1
        for f in feats[i]:
            if f in vocab:
                cnt[y[i], vocab[f]] += 1
    logp = np.log(cnt / cnt.sum(1, keepdims=True))
    logprior = np.log(prior / prior.sum())
    pred = []
    for i in te:
        sc = logprior.copy()
        for f in feats[i]:
            if f in vocab:
                sc += logp[:, vocab[f]]
        pred.append(int(sc[1] > sc[0]))
    return np.array(pred), vocab


def coverage(feats, vocab, idx):
    hit = tot = 0
    for i in idx:
        for f in feats[i]:
            tot += 1
            hit += (f in vocab)
    return hit / max(1, tot)


# ----------------------------------------------------------------------
# 4. 重复 20 次随机划分
# ----------------------------------------------------------------------
REPEAT = 20
acc = {"word": [], "char12": [], "char1": []}
dim = {"word": [], "char12": [], "char1": []}
cov = {"word": [], "char12": [], "char1": []}

for r in range(REPEAT):
    rs = np.random.RandomState(1000 + r)
    idx = rs.permutation(N_DOC)
    tr, te = idx[:450], idx[450:]
    for kind in ["word", "char12", "char1"]:
        feats, _ = featurize(kind, segs, texts, idx=tr)
        pred, vocab = fit_predict(feats, labels, tr, te)
        acc[kind].append(np.mean(pred == labels[te]))
        dim[kind].append(len(vocab))
        cov[kind].append(coverage(feats, vocab, te))

print("\n=== 三种输入的表示规模与准确率（%d 次随机划分）===" % REPEAT)
for kind, name in [("word", "分词+词袋"), ("char12", "字+字bigram"), ("char1", "仅字")]:
    print("%-12s：维度 %6.1f，覆盖率 %.4f，准确率 %.4f ± %.4f"
          % (name, np.mean(dim[kind]), np.mean(cov[kind]),
             np.mean(acc[kind]), np.std(acc[kind])))

# 配对差：同一划分下两两相减，方差比独立比较小得多
for a, b in [("word", "char12"), ("word", "char1"), ("char12", "char1")]:
    d = np.array(acc[a]) - np.array(acc[b])
    print("%s - %s：均值 %+.4f，标准差 %.4f，均值/标准差 %.2f"
          % (a, b, d.mean(), d.std(), abs(d.mean()) / max(1e-9, d.std())))

# 维度膨胀倍数
print("\n维度比：字+bigram / 词袋 = %.1f 倍，仅字 / 词袋 = %.1f 倍"
      % (np.mean(dim["char12"]) / np.mean(dim["word"]),
         np.mean(dim["char1"]) / np.mean(dim["word"])))
print("字表大小 %d，字 bigram 种数 %d"
      % (len({c for t in texts for c in t}),
         len({t[i:i + 2] for t in texts for i in range(len(t) - 1)})))

# 单篇出现次数：词袋的稀疏度
avg_len = np.mean([len(s) for s in segs])
print("平均每篇 %.2f 个词 / %.2f 个字：字模型的序列长 %.1f 倍于词模型"
      % (avg_len, np.mean([len(t) for t in texts]),
         np.mean([len(t) for t in texts]) / avg_len))

# ----------------------------------------------------------------------
# 5. 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
names = ["分词+词袋", "字+bigram", "仅字"]
keys = ["word", "char12", "char1"]
colors = ["#2b6cb0", "#38a169", "#a0aec0"]

ax = axes[0]
vals = [np.mean(dim[k]) for k in keys]
ax.bar(names, vals, color=colors, width=0.55)
ax.set_yscale("log")
ax.set_ylabel("特征维度（log）")
ax.set_title("维度：字的 n-gram 要贵一个量级")
for i, v in enumerate(vals):
    ax.text(i, v * 1.4, "%.0f" % v, ha="center", fontsize=9)
ax.grid(alpha=0.25, axis="y", which="both")

ax = axes[1]
vals = [np.mean(cov[k]) * 100 for k in keys]
err = [np.std(cov[k]) * 100 for k in keys]
ax.bar(names, vals, yerr=err, color=colors, width=0.55, capsize=4)
ax.set_ylim(0, 110)
ax.set_ylabel("测试集特征覆盖率（%）")
ax.set_title("分词丢的是未登录词，字不丢")
for i, v in enumerate(vals):
    ax.text(i, v + 3, "%.1f" % v, ha="center", fontsize=9)
ax.grid(alpha=0.25, axis="y")

ax = axes[2]
means = [np.mean(acc[k]) for k in keys]
stds = [np.std(acc[k]) for k in keys]
ax.bar(names, means, yerr=stds, color=colors, width=0.55, capsize=4)
for i, k in enumerate(keys):
    ax.scatter(np.full(REPEAT, i) + rng.uniform(-0.12, 0.12, REPEAT),
               acc[k], s=9, color="#1a202c", alpha=0.5)
ax.set_ylim(0.5, 1.0)
ax.set_ylabel("测试准确率")
ax.set_title("均值 ± 标准差：差距落在重复实验的噪声里")
for i, v in enumerate(means):
    ax.text(i, v + 0.035, "%.3f" % v, ha="center", fontsize=9)
ax.grid(alpha=0.25, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_02_seg_or_not.png"), dpi=150,
            bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_02_seg_or_not.png")
