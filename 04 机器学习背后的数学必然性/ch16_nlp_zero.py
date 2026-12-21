# -*- coding: utf-8 -*-
"""nlp zero：最小熵原理下的无监督词库构建。

把语料看成字符序列，任何分词方案的编码长度都是
    L = -sum_w c_w log(c_w / C)
最小熵 = 最大压缩：合并一个词对 (a,b) 当且仅当它们的互信息
    I(a,b) = log[ p(ab) / (p(a) p(b)) ]
足够大。脚本用合成语料验证贪心合并会降低 L 并恢复真实词表。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(11)

TRUE_WORDS = [c + v for c in "bcdf" for v in "aeio"]
probs = np.array([1.0 / (i + 1) ** 1.1 for i in range(len(TRUE_WORDS))])
probs = probs / probs.sum()

N_SENT = 3000
sentences = []
for _ in range(N_SENT):
    k = np.random.randint(6, 12)
    words = np.random.choice(len(TRUE_WORDS), size=k, p=probs)
    sentences.append(list("".join(TRUE_WORDS[i] for i in words)))


def counts_of(seqs):
    c1 = {}
    c2 = {}
    npairs = 0
    for s in seqs:
        for t in s:
            c1[t] = c1.get(t, 0) + 1
        for a, b in zip(s, s[1:] + s[:1]):   # 环形边界，保证配对数 = token 数
            c2[(a, b)] = c2.get((a, b), 0) + 1
            npairs += 1
    return c1, c2, npairs


def description_length(seqs):
    c1, _, _ = counts_of(seqs)
    C = sum(c1.values())
    return -sum(c * np.log(c / C) for c in c1.values()), C


def mi_table(seqs):
    c1, c2, npairs = counts_of(seqs)
    C = sum(c1.values())
    table = {}
    for (a, b), c in c2.items():
        pab = c / npairs
        pa = c1[a] / C
        pb = c1[b] / C
        table[(a, b)] = np.log(pab / (pa * pb) + 1e-300)
    return table, c2


def apply_merge(seqs, a, b):
    new = a + b
    out = []
    for s in seqs:
        r, i = [], 0
        while i < len(s):
            if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                r.append(new)
                i += 2
            else:
                r.append(s[i])
                i += 1
        out.append(r)
    return out


def greedy_merge(seqs, min_count=8, min_mi=0.0, max_rounds=30):
    seqs = [list(s) for s in seqs]
    merges = []
    for _ in range(max_rounds):
        table, c2 = mi_table(seqs)
        cand = [(v, p) for p, v in table.items()
                if len(p[0]) == 1 and len(p[1]) == 1 and c2[p] >= min_count and v > min_mi]
        if not cand:
            break
        best_mi, best = max(cand)
        a, b = best
        seqs = apply_merge(seqs, a, b)
        merges.append((a + b, best_mi))
    return seqs, merges


L_char, C_char = description_length(sentences)
true_seqs = []
for s in sentences:
    raw = "".join(s)
    true_seqs.append([raw[i:i + 2] for i in range(0, len(raw), 2)])
L_true, C_true = description_length(true_seqs)

found_seqs, merges = greedy_merge(sentences, min_count=100, min_mi=0.05, max_rounds=20)
L_found, C_found = description_length(found_seqs)

vocab = set(t for s in found_seqs for t in s if len(t) > 1)
truth = set(TRUE_WORDS)
tp = len(vocab & truth)
precision = tp / len(vocab) if vocab else 0.0
recall = tp / len(truth)
f1 = 2 * precision * recall / (precision + recall + 1e-12)

table0, c20 = mi_table(sentences)
true_mi = [table0[(w[0], w[1])] for w in TRUE_WORDS]
allc = [c for s in sentences for c in s]
np.random.shuffle(allc)
shuffled, pos = [], 0
for s in sentences:
    shuffled.append(allc[pos:pos + len(s)])
    pos += len(s)
table_shuf, _ = mi_table(shuffled)
shuf_mi = [table_shuf[(w[0], w[1])] for w in TRUE_WORDS]

fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
axes[0].bar(["chars", "true words", "greedy merges"], [L_char, L_true, L_found],
            color=["#888", "#4c72b0", "#c44e52"])
axes[0].set_ylabel("corpus code length (nats)")
axes[0].set_title("minimum entropy = maximum compression")

axes[1].hist(true_mi, bins=12, alpha=0.7, label="corpus")
axes[1].hist(shuf_mi, bins=12, alpha=0.7, label="shuffled chars")
axes[1].set_xlabel("mutual information I(a,b)")
axes[1].set_ylabel("count")
axes[1].set_title("MI selects the merges")
axes[1].legend(fontsize=8)

mi_seq = [m[1] for m in merges]
axes[2].plot(np.arange(1, len(mi_seq) + 1), mi_seq, "o-")
axes[2].set_xlabel("merge round"); axes[2].set_ylabel("best MI")
axes[2].set_title("greedy merge trace")

plt.tight_layout()
plt.savefig("fig_04_16_nlp_zero.png", dpi=150, bbox_inches="tight")
plt.close()

print("corpus: %d sentences, %d chars, %d true-word tokens" % (N_SENT, C_char, C_true))
print("L_char = %.6f, L_true = %.6f, L_found = %.6f" % (L_char, L_true, L_found))
print("compression vs chars: true %.6f%%, found %.6f%%"
      % (100 * (1 - L_true / L_char), 100 * (1 - L_found / L_char)))
print("merges =", len(merges), " discovered vocab =", len(vocab))
print("precision = %.6f, recall = %.6f, F1 = %.6f" % (precision, recall, f1))
print("mean MI true pairs: corpus = %.6f, shuffled = %.6f"
      % (np.mean(true_mi), np.mean(shuf_mi)))
print("merge MI range = %.6f ~ %.6f" % (min(m[1] for m in merges), max(m[1] for m in merges)))
print("vocab =", sorted(vocab))
