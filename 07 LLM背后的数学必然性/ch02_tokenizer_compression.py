"""
第2章补充实验：分词器的两个压缩目标——定权长度（BPE）vs 最小熵（Unigram）

实验一：均匀随机字节序列。
   BPE 的目标（序列长度，即 bytes/token）可以一路变好；
   但在留出集上，每字节真正付出的比特数恒为 log2(K)——
   Unigram 的目标函数在这里没有可改进的空间，所以它拒绝继续合并。

实验二：Zipf 分布的合成语料（训练/留出集分离）。
   同一份语料上分别训练 BPE 与 Unigram，对比
   (a) bytes/token、(b) bits/byte 随词表大小的变化，并画出信源熵下界。

运行：python ch02_tokenizer_compression.py
输出：fig_07_02_02.png
"""

import os
import math
import random
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


# ----------------------------------------------------------------------
# 中文字体
# ----------------------------------------------------------------------
def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC',
                 'Source Han Sans SC', 'WenQuanYi Micro Hei']:
        try:
            fp = fm.FontProperties(family=name)
            path = fm.findfont(fp)
            if path and os.path.exists(path):
                return fp, name
        except Exception:
            continue
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc',
                 'C:/Windows/Fonts/simsun.ttc']:
        if os.path.exists(path):
            fp = fm.FontProperties(fname=path)
            return fp, fp.get_name()
    return fm.FontProperties(family='DejaVu Sans'), 'DejaVu Sans'


chinese_font, font_name = get_chinese_font()
plt.rcParams['font.sans-serif'] = [font_name, 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False


def logsumexp(vals):
    m = max(vals)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(v - m) for v in vals))


# ----------------------------------------------------------------------
# BPE：从细到粗的贪心合并，目标是"序列长度最短"（每个 token 代价恒为 1）
# ----------------------------------------------------------------------
def _apply_merge(seqs, a, b, new_id):
    out_all = []
    for s in seqs:
        out, i = [], 0
        while i < len(s):
            if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(s[i])
                i += 1
        out_all.append(out)
    return out_all


def _snapshot(tr, te, n_bytes):
    """词表大小、留出集 bytes/token、留出集 bits/byte（无记忆 token 码）"""
    vocab = len(set(x for s in tr for x in s))
    freq = Counter(x for s in te for x in s)
    n_tokens = sum(freq.values())
    bits = -sum(c * math.log2(c / n_tokens) for c in freq.values())
    return (vocab, n_bytes / n_tokens, bits / n_bytes)


def bpe_learn(train_seqs, num_merges, test_seqs=None, log_every=50):
    tr = [list(s) for s in train_seqs]
    te = [list(s) for s in test_seqs] if test_seqs is not None else None
    n_bytes = sum(len(s) for s in test_seqs) if test_seqs is not None else 0
    history = [_snapshot(tr, te, n_bytes)] if te is not None else []
    next_id = 65536

    for step in range(num_merges):
        pairs = Counter()
        for s in tr:
            for a, b in zip(s, s[1:]):
                pairs[(a, b)] += 1
        if not pairs:
            break
        (a, b), _ = pairs.most_common(1)[0]
        new_id = next_id + step
        tr = _apply_merge(tr, a, b, new_id)
        if te is not None:
            te = _apply_merge(te, a, b, new_id)
        if te is not None and (step + 1) % log_every == 0:
            history.append(_snapshot(tr, te, n_bytes))

    if te is not None:
        history.append(_snapshot(tr, te, n_bytes))
    return history


# ----------------------------------------------------------------------
# Unigram：最大化语料（对所有切分求和）的似然 = 最小化总描述长度
# ----------------------------------------------------------------------
def build_candidate_vocab(sentences, max_len=8, min_count=5):
    cnt = Counter()
    for s in sentences:
        n = len(s)
        for i in range(n):
            for L in range(1, min(max_len, n - i) + 1):
                cnt[s[i:i + L]] += 1
    vocab = {w: c for w, c in cnt.items() if c >= min_count}
    for s in sentences:  # 单字符必须保留，保证任何串都可切分
        for i in range(len(s)):
            vocab.setdefault(s[i:i + 1], 1)
    return vocab


def make_edges(sentence, logp):
    edges = [[] for _ in range(len(sentence))]
    for i in range(len(sentence)):
        for L in range(1, len(sentence) - i + 1):
            w = sentence[i:i + L]
            if w in logp:
                edges[i].append((i + L, w, logp[w]))
    return edges


def forward_backward(sentence, logp):
    n = len(sentence)
    edges = make_edges(sentence, logp)
    alpha = [-math.inf] * (n + 1)
    alpha[0] = 0.0
    for i in range(n):
        if alpha[i] == -math.inf:
            continue
        for j, _, lp in edges[i]:
            alpha[j] = logsumexp([alpha[j], alpha[i] + lp])
    beta = [-math.inf] * (n + 1)
    beta[n] = 0.0
    for i in range(n - 1, -1, -1):
        vals = [lp + beta[j] for j, _, lp in edges[i]]
        if vals:
            beta[i] = logsumexp(vals)
    return edges, alpha, beta, alpha[n]


def unigram_em(sentences, vocab, n_iter=6):
    total = sum(vocab.values())
    logp = {w: math.log(c / total) for w, c in vocab.items()}

    for it in range(n_iter):
        expected = Counter()
        logZ_total = 0.0
        for s in sentences:
            edges, alpha, beta, logZ = forward_backward(s, logp)
            logZ_total += logZ
            n = len(s)
            for i in range(n):
                if alpha[i] == -math.inf:
                    continue
                for j, w, lp in edges[i]:
                    if beta[j] != -math.inf:
                        expected[w] += math.exp(alpha[i] + lp + beta[j] - logZ)
        tot = sum(expected.values())
        logp = {w: math.log(max(expected[w], 1e-12) / tot) for w in vocab}
        print(f"  EM 第 {it + 1} 轮：平均每句对数似然 {logZ_total / len(sentences):.4f}")

    multi_mass = sum(math.exp(lp) for w, lp in logp.items() if len(w) > 1)
    print(f"  多字符 token 的总概率质量：{multi_mass:.3f}")
    return logp


def eval_unigram(sentences, logp, vocab_size):
    """截断到 vocab_size，重新归一化，返回 (词表大小, bytes/token, bits/byte)"""
    ranked = sorted(logp.items(), key=lambda kv: -kv[1])
    keep = set(w for w, _ in ranked[:vocab_size])
    for s in sentences:
        for i in range(len(s)):
            keep.add(s[i:i + 1])

    Z = sum(math.exp(lp) for w, lp in logp.items() if w in keep)
    lp2 = {w: lp - math.log(Z) for w, lp in logp.items() if w in keep}

    n_bytes = sum(len(s) for s in sentences)
    total_nll, total_tokens = 0.0, 0.0
    for s in sentences:
        edges, alpha, beta, logZ = forward_backward(s, lp2)
        if logZ == -math.inf:
            return None
        total_nll += -logZ
        n = len(s)
        for i in range(n):
            if alpha[i] == -math.inf:
                continue
            for j, w, lp in edges[i]:
                if beta[j] != -math.inf:
                    total_tokens += math.exp(alpha[i] + lp + beta[j] - logZ)
    return (len(keep), n_bytes / total_tokens, total_nll / n_bytes / math.log(2))


# ----------------------------------------------------------------------
# 实验一：均匀随机字节
# ----------------------------------------------------------------------
def exp_uniform(K=8, n_train=40000, n_test=8000, num_merges=240, seed=0):
    rng = random.Random(seed)
    train = bytes(rng.randrange(K) for _ in range(n_train))
    test = bytes(rng.randrange(K) for _ in range(n_test))

    bpe_hist = bpe_learn([[b for b in train]], num_merges, [[b for b in test]], log_every=20)

    # Unigram：候选词为 K 元字母表上的所有 1..4 长度串
    from itertools import product
    vocab = Counter()
    for L in range(1, 5):
        for tup in product(range(K), repeat=L):
            vocab[bytes(tup)] = 1
    train_sents = [train[i:i + 50] for i in range(0, n_train, 50)]
    test_sents = [test[i:i + 50] for i in range(0, n_test, 50)]
    print("\n=== 实验一：均匀随机字节（K=%d）===" % K)
    logp = unigram_em(train_sents, vocab, n_iter=3)

    uni_curve = [eval_unigram(test_sents, logp, len(vocab))]

    print(f"理论下界：每个字节 {math.log2(K):.4f} bit，任何无损编码都无法更低")
    print(f"BPE：留出集 bytes/token 从 {bpe_hist[0][1]:.3f} 升到 {bpe_hist[-1][1]:.3f}（目标一路变好）")
    print(f"BPE：留出集 bits/byte 始终约为 {bpe_hist[-1][2]:.3f}")
    warn = "" if not uni_curve else f"{uni_curve[0][2]:.4f}"
    print(f"Unigram：留出集 bits/byte = {warn}")
    return bpe_hist, uni_curve, math.log2(K)


# ----------------------------------------------------------------------
# 实验二：Zipf 合成语料
# ----------------------------------------------------------------------
def synth_corpus(seed=1, n_train=8000, n_test=1500):
    rng = random.Random(seed)
    letters = 'abcdefghijklmnopqrst'
    types = set()
    while len(types) < 300:
        L = rng.randint(2, 6)
        types.add(''.join(rng.choice(letters) for _ in range(L)))
    types = list(types)
    rng.shuffle(types)
    weights = np.array([1.0 / (i + 1) ** 1.1 for i in range(300)])
    weights /= weights.sum()

    rs = np.random.RandomState(seed)
    idx_tr = rs.choice(300, size=n_train, p=weights)
    idx_te = rs.choice(300, size=n_test, p=weights)
    train = ' '.join(types[i] for i in idx_tr) + ' '
    test = ' '.join(types[i] for i in idx_te) + ' '

    mean_len = float(sum(weights[i] * (len(types[i]) + 1) for i in range(300)))
    entropy_floor = float(-np.sum(weights * np.log2(weights)) / mean_len)
    return train, test, entropy_floor


def exp_zipf():
    train, test, floor = synth_corpus()
    print("\n=== 实验二：Zipf 合成语料 ===")
    print(f"训练集 {len(train)} 字符，留出集 {len(test)} 字符，信源熵约 {floor:.3f} bit/byte")

    bpe_hist = bpe_learn([[ord(c) for c in train]], 700,
                         [[ord(c) for c in test]], log_every=60)

    tr_sents = train.split(' ')
    tr_sents = [s + ' ' for s in tr_sents[:-1]] + [tr_sents[-1]]
    te_sents = test.split(' ')
    te_sents = [s + ' ' for s in te_sents[:-1]] + [te_sents[-1]]

    vocab = build_candidate_vocab(tr_sents, max_len=8, min_count=2)
    print(f"Unigram 候选词表大小：{len(vocab)}")
    logp = unigram_em(tr_sents, vocab, n_iter=6)

    sizes = [60, 100, 150, 200, 250, 300, 400, 500, 700, 1000, 1500]
    uni_curve = [r for r in (eval_unigram(te_sents, logp, v) for v in sizes) if r]

    print("\n词表大小 | BPE bytes/token | BPE bits/byte | Uni bytes/token | Uni bits/byte")
    for v, bpt, bpb in uni_curve:
        closest = min(bpe_hist, key=lambda h: abs(h[0] - v))
        print(f"{v:>8} | {closest[1]:>15.3f} | {closest[2]:>13.3f} | "
              f"{bpt:>15.3f} | {bpb:>13.3f}")
    return bpe_hist, uni_curve, floor


# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
def main():
    bpe_u, uni_u, log2K = exp_uniform()
    bpe_z, uni_z, floor = exp_zipf()

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))

    # (a) 均匀随机字节
    ax = axes[0]
    ax.plot([h[0] for h in bpe_u], [h[1] for h in bpe_u], 'b-o', ms=3, label='BPE 的 bytes/token')
    ax.set_xlabel('词表大小', fontproperties=chinese_font)
    ax.set_ylabel('BPE：bytes / token ↑', fontproperties=chinese_font, color='b')
    ax.tick_params(axis='y', labelcolor='b')
    ax2 = ax.twinx()
    ax2.plot([h[0] for h in bpe_u], [h[2] for h in bpe_u], 'b--o', ms=2, alpha=0.6,
             label='BPE 码的 bits/byte')
    if uni_u:
        ax2.axhline(y=uni_u[0][2], color='g', linestyle='-', linewidth=2,
                    label='Unigram 的 bits/byte')
    ax2.axhline(y=log2K, color='gray', linestyle=':', linewidth=1.2, label='熵下界 log2(K)')
    ax2.set_ylabel('留出集 bits / byte', fontproperties=chinese_font, color='g')
    ax2.tick_params(axis='y', labelcolor='g')
    ax2.set_ylim(log2K - 1.6, log2K + 1.6)
    ax.set_title('均匀随机字节：长度在涨，熵不动', fontproperties=chinese_font)
    ax.grid(True, alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, prop=chinese_font, fontsize=8, loc='upper left')

    # (b) Zipf：bytes/token
    ax = axes[1]
    ax.plot([h[0] for h in bpe_z], [h[1] for h in bpe_z], 'b-o', ms=3, label='BPE')
    ax.plot([v for v, _, _ in uni_z], [b for v, b, _ in uni_z], 'g-s', ms=4, label='Unigram')
    ax.set_xlabel('词表大小', fontproperties=chinese_font)
    ax.set_ylabel('bytes / token ↑', fontproperties=chinese_font)
    ax.set_title('BPE 的目标：词表越大，"压缩率"越高', fontproperties=chinese_font)
    ax.legend(prop=chinese_font)
    ax.grid(True, alpha=0.25)

    # (c) Zipf：bits/byte
    ax = axes[2]
    ax.plot([h[0] for h in bpe_z], [h[2] for h in bpe_z], 'b-o', ms=3, label='BPE')
    ax.plot([v for v, _, _ in uni_z], [b for v, _, b in uni_z], 'g-s', ms=4, label='Unigram')
    ax.axhline(y=floor, color='gray', linestyle='--', linewidth=1.2, label='信源熵（下界）')
    ax.set_xlabel('词表大小', fontproperties=chinese_font)
    ax.set_ylabel('留出集 bits / byte ↓', fontproperties=chinese_font)
    ax.set_title('同词表规模下 Unigram 更接近熵下界', fontproperties=chinese_font)
    ax.legend(prop=chinese_font)
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out = 'fig_07_02_02.png'
    if os.path.exists(out):
        os.remove(out)
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"\n图表已保存至 {out}")
    plt.show()


if __name__ == '__main__':
    main()
