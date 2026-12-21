# -*- coding: utf-8 -*-
"""
Perturbed Masking：用 MLM 的"留一扰动"相关矩阵做无监督分词
（苏剑林《无监督分词和句法分析！原来BERT还可以这样用》 https://spaces.ac.cn/archives/7476）

相关性定义（原文）：

    f(x_i, x_j) = || H(x \\ {x_i})_i - H(x \\ {x_i, x_j})_i ||_2

即：把第 i 个 token 遮住后，位置 i 的输出，与"再遮住第 j 个 token"后的
输出之间的距离——它度量了 j 对 i 的"影响力"。

本脚本不去加载 BERT（要求纯 numpy、离线、秒级），而是用一个**单层 PMI 注意力**
作为 MLM 上下文编码器的替身：字符 embedding 取 one-hot，位置 i 的输出是
"对其他 token 的 PMI 加权平均"。这与 BERT 的机制同构：PMI 高（常常同属一个词）
的 token 互相占据对方输出的主要质量，遮掉它，输出分布才会大幅移动。

分词规则：相邻相关度 s_i = (f(x_i,x_{i+1}) + f(x_{i+1},x_i)) / 2，
s_i 低于阈值就在 i 与 i+1 之间切开。阈值用 Otsu（最大化类间方差）无监督选取。

运行：python ch03_perturbed_masking.py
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

rng = np.random.default_rng(2020)
out_dir = os.path.dirname(os.path.abspath(__file__))

V = 16                      # 字符表大小
WORDS = [(2 * k, 2 * k + 1) for k in range(8)]   # 真实词表：8 个双字词
N_WORD_PER_SENT = 8


WP = 1.0 / np.arange(1, len(WORDS) + 1)
WP = WP / WP.sum()


def gen_corpus(n_sent):
    """每条句子由 8 个词拼接（词频服从 Zipf，使 PMI 有真实的强弱谱）"""
    wid = rng.choice(len(WORDS), size=(n_sent, N_WORD_PER_SENT), p=WP)
    chars = np.zeros((n_sent, 2 * N_WORD_PER_SENT), dtype=int)
    for w, (a, b) in enumerate(WORDS):
        m = wid == w
        chars[:, 0::2][m] = a
        chars[:, 1::2][m] = b
    return chars


def pmi_matrix(corpus):
    """窗口内（距离 <= 2，权重 1/d）共现的逐点互信息"""
    n_sent, L = corpus.shape
    C = np.zeros((V, V))
    for s in corpus:
        for a in range(L):
            for b in range(a + 1, min(a + 3, L)):
                w = 1.0 / (b - a)
                C[s[a], s[b]] += w
                C[s[b], s[a]] += w
    C += 1e-3
    P = C / C.sum()
    pa = P.sum(1, keepdims=True)
    pmi = np.log(P / (pa @ pa.T))
    np.fill_diagonal(pmi, 0.0)
    return pmi


def relevance_matrix(seq, pmi, T=1.0):
    """对一条句子算 T×T 相关矩阵（PMI 注意力 + 留一扰动）

    遮住 j 后第 i 行输出为 (h_i - w_ij e_j)/(1 - w_ij)，故可整句向量化。
    """
    L = len(seq)
    W = np.exp(pmi[np.ix_(seq, seq)] / T)
    np.fill_diagonal(W, 0.0)
    Wn = W / W.sum(1, keepdims=True)
    E = np.eye(V)[seq]                                   # L×V，one-hot
    h0 = Wn @ E                                          # L×V
    denom = 1.0 - Wn                                     # L×L
    h2 = (h0[:, None, :] - Wn[:, :, None] * E[None, :, :]) / denom[:, :, None]
    return np.linalg.norm(h0[:, None, :] - h2, axis=2)


def adjacent_scores(F):
    L = F.shape[0]
    return np.array([0.5 * (F[i, i + 1] + F[i + 1, i]) for i in range(L - 1)])


def eer_threshold(a, b):
    """等错误率分界：使 P(词内被误切) = P(跨词被误并) 的阈值"""
    grid = np.unique(np.concatenate([a, b]))
    fa = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    fb = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(grid[np.argmin(np.abs(fa - (1.0 - fb)))])


# ----------------------------------------------------------------------
# 语料与相关矩阵
# ----------------------------------------------------------------------
train = gen_corpus(3000)
test = gen_corpus(400)
pmi = pmi_matrix(train)

# 相关度：每句只算一次，供后续所有阈值复用
scores = [adjacent_scores(relevance_matrix(seq, pmi)) for seq in test]
s_in = np.concatenate([s[0::2] for s in scores])
s_out = np.concatenate([s[1::2] for s in scores])

thr = eer_threshold(s_in, s_out)


def segment_f1(t):
    tp = fp = fn = 0
    for s in scores:
        pred = s < t
        true = np.zeros_like(pred); true[1::2] = True     # 词间（1,3,5,...）才是真实边界
        tp += np.sum(pred & true); fp += np.sum(pred & ~true); fn += np.sum(~pred & true)
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return tp, fp, fn, 2 * p * r / max(p + r, 1e-12)


# 分词精度：预测的切点 = 相关度低于阈值的位置
tp, fp, fn, f1 = segment_f1(thr)

# 对称性：f(i,j) 与 f(j,i) 的差
F0 = relevance_matrix(test[0], pmi)
asym = np.abs(F0 - F0.T).max()

# 阈值稳健性：上下浮动 20% 时的 F1
rob = [segment_f1(thr * sc)[3] for sc in [0.8, 1.0, 1.2, 1.4]]

pmi_in = np.array([pmi[a, b] for a, b in WORDS])
pmi_out = np.array([pmi[a, b] for a, b in [(1, 2), (3, 4), (5, 6), (7, 8),
                                          (9, 10), (11, 12), (13, 14), (15, 0)]])

print("=== Perturbed Masking 相关矩阵（PMI 注意力替身）===")
print("词内 PMI 均值 %.4f，跨词 PMI 均值 %.4f" % (pmi_in.mean(), pmi_out.mean()))
print("词内相邻相关度 %.6f，跨词相邻相关度 %.6f，比值 %.2f"
      % (s_in.mean(), s_out.mean(), s_in.mean() / s_out.mean()))
print("等错误率分界阈值 %.6f，EER = %.4f"
      % (thr, (s_in < thr).mean()))
print("分词 P/R/F1 = %.4f / %.4f / %.4f"
      % (tp / max(tp + fp, 1), tp / max(tp + fn, 1), f1))
print("切点总数 tp=%d fp=%d fn=%d" % (tp, fp, fn))
print("related 矩阵最大不对称 |f(i,j)-f(j,i)| = %.3e" % asym)
print("阈值 0.8/1.0/1.2/1.4 倍时 F1 = " + " / ".join("%.4f" % r for r in rob))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

ax = axes[0]
im = ax.imshow(F0, cmap="viridis")
ax.set_title("相关矩阵 $f(i,j)$（16 个字符 = 8 个词）")
ax.set_xlabel("$j$"); ax.set_ylabel("$i$")
for k in range(0, 16, 2):
    ax.axhline(k - 0.5, color="w", lw=0.8, alpha=0.7)
    ax.axvline(k - 0.5, color="w", lw=0.8, alpha=0.7)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

ax = axes[1]
ax.hist(s_out, bins=60, alpha=0.75, label="跨词相邻", color="#c53030", density=True)
ax.hist(s_in, bins=60, alpha=0.75, label="词内相邻", color="#2b6cb0", density=True)
ax.axvline(thr, color="k", ls="--", lw=1.5, label="等错误率分界")
ax.set_xlabel("相邻相关度 $s_i$"); ax.set_ylabel("密度")
ax.set_title("词内与跨词分成两簇，词内长尾伸进跨词区")
ax.legend(fontsize=9); ax.grid(alpha=0.25)

ax = axes[2]
ax.plot(np.sort(s_out), np.linspace(0, 1, len(s_out)), lw=2,
        color="#c53030", label="跨词 CDF $F_{out}$")
ax.plot(np.sort(s_in), np.linspace(0, 1, len(s_in)), lw=2,
        color="#2b6cb0", label="词内 CDF $F_{in}$")
ax.axvline(thr, color="k", ls="--", lw=1.5, label="等错误率分界")
ax.set_xlabel("相邻相关度 $s_i$"); ax.set_ylabel("累积概率")
ax.set_title("两条 CDF 的交点给出唯一阈值")
ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.25)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_03_perturbed_masking.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("图已保存：fig_07_03_perturbed_masking.png")
