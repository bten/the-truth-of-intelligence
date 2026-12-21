# -*- coding: utf-8 -*-
"""
BytePiece：更高压缩率的 Tokenizer——从 n-gram 统计到 Viterbi 分词
参考：苏剑林《BytePiece：更纯粹、更高压缩率的Tokenizer》
      https://spaces.ac.cn/archives/9752

四个数值事实：
  1) 256 个单字节 token 保证无损重构，任何文本都能逐字节还原；
  2) 词表越大，压缩率（bytes/token）越高，但边际收益递减；
  3) 以 n-gram 频数剪枝选出的长 piece，在 Viterbi 下会被优先选中；
  4) 有些词永远不会被切分出来（p(w1)p(w2) > p(w1w2)），属于应当剪掉的死词。

运行：python ch02_bytepiece.py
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

# 中英混合的小语料（真实场景中会是 GB 级原始文本）
zh_words = np.array(["广州", "白云", "机场", "今天", "热闹", "游客", "太阳", "路灯", "街道", "天气",
                     "不错", "城市", "朋友", "公园", "地铁", "电脑", "手机", "学习", "工作", "生活",
                     "问题", "方法", "时间", "历史", "文化", "经济", "科学", "技术", "音乐", "电影"])
en_words = np.array(["import", "numpy", "pandas", "weather", "nice", "today", "model", "token",
                     "data", "train", "test", "sample", "output", "input", "vector", "matrix",
                     "error", "result", "method", "system", "loss", "batch", "layer", "cache"])
sentences = []
for _ in range(600):
    if rng.random() < 0.5:
        sentences.append("".join(rng.choice(zh_words, 10)))
    else:
        sentences.append(" ".join(rng.choice(en_words, 8)))
text = "。".join(sentences)
data = text.encode("utf-8")
print("=== 语料 ===")
print("字符数 = %d, 字节数 = %d（汉字 3 字节、英文字母 1 字节）" % (len(text), len(data)))

MAXLEN = 6
# ---------- 1. 统计 n-gram 频数 ----------
counts = {}
for L in range(1, MAXLEN + 1):
    for i in range(len(data) - L + 1):
        piece = data[i:i + L]
        counts[piece] = counts.get(piece, 0) + 1
print("候选 piece 总数（长度 1~%d）= %d" % (MAXLEN, len(counts)))


def build_vocab(vocab_size):
    single = [bytes([b]) for b in range(256)]
    cand = [(c * len(p), p) for p, c in counts.items() if len(p) > 1]
    cand.sort(reverse=True)
    return set(single + [p for _, p in cand[:vocab_size - 256]])


def tokenize_viterbi(data, vocab, logp):
    """一元文法最大概率路径：复杂度 O(L * MAXLEN)"""
    n = len(data)
    best = np.full(n + 1, -np.inf)
    prev = np.zeros(n + 1, dtype=int)
    best[0] = 0.0
    for i in range(1, n + 1):
        for L in range(1, min(MAXLEN, i) + 1):
            piece = data[i - L:i]
            if piece in vocab:
                val = best[i - L] + logp.get(piece, -30.0)
                if val > best[i]:
                    best[i], prev[i] = val, L
    toks, i = [], n
    while i > 0:
        toks.append(data[i - prev[i]:i])
        i -= prev[i]
    return toks[::-1]


# ---------- 2. 不同词表大小下的压缩率 ----------
print("\n=== 词表大小与压缩率（bytes/token）===")
ratios, touched = [], []
for V in (256, 384, 512, 768, 1024, 2048, 4096):
    vocab = build_vocab(V)
    N = len(data)
    logp = {p: np.log(counts.get(p, 1) / N) for p in vocab}
    toks = tokenize_viterbi(data, vocab, logp)
    ratio = len(data) / len(toks)
    ratios.append(ratio)
    touched.append(len(set(toks)) / len(vocab))
    rec = b"".join(toks) == data
    print("V = %4d: tokens = %5d, 压缩率 = %.3f bytes/token, 无损 = %s, 被用到的词占比 = %.3f"
          % (V, len(toks), ratio, rec, touched[-1]))

print("\n=== 对照 ===")
print("纯 Byte 分词：压缩率 = 1.000 bytes/token")
print("纯 Char 分词：汉字 3 bytes/token，英文 1 bytes/token")

# ---------- 3. 死词检测 ----------
vocab = build_vocab(1024)
logp = {p: np.log(counts.get(p, 1) / len(data)) for p in vocab}
toks = tokenize_viterbi(data, vocab, logp)
used = set(toks)
dead = [p for p in vocab if len(p) > 1 and p not in used]
print("\n=== 剪枝 ===")
print("V = 1024 时，词表中未被切分出来的多字节 piece 数 = %d" % len(dead))

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
Vs = [256, 384, 512, 768, 1024, 2048, 4096]
axes[0].plot(Vs, ratios, "o-")
axes[0].set_xscale("log", base=2)
axes[0].set_xlabel("词表大小 V")
axes[0].set_ylabel("压缩率（bytes/token）")
axes[0].set_title("词表越大压缩率越高，边际递减")
axes[0].grid(alpha=0.3)
axes[0].set_xticks(Vs)
axes[0].set_xticklabels([str(v) for v in Vs], fontsize=8)

axes[1].bar(["Byte 级", "Char 级（中）", "Char 级（英）"],
            [1.0, 3.0, 1.0], color=["tab:gray", "tab:orange", "tab:green"])
axes[1].axhline(ratios[-1], color="tab:blue", ls="--",
                label="V=4096: %.2f" % ratios[-1])
axes[1].set_ylabel("bytes/token")
axes[1].set_title("不同颗粒度的压缩率对比")
axes[1].grid(alpha=0.3, axis="y")
axes[1].legend()

plt.tight_layout()
plt.savefig("fig_07_02_bytepiece.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_02_bytepiece.png")
