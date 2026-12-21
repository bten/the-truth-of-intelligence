# -*- coding: utf-8 -*-
"""
PEGASUS 式伪摘要预训练：用贪心 LCS 挑选 gap sentences
参考：苏剑林《T5 PEGASUS：开源一个中文生成式预训练模型》
      https://spaces.ac.cn/archives/8209

核心思想：从 n 个句子的文档中挑出约 n/4 个句子，使"选中句子拼接"与
"剩余句子拼接"的最长公共子序列（LCS）尽可能长，然后把前者当作摘要、
后者当作原文，构成 (原文, 摘要) 伪监督对。
脚本做三件事：
  1) 复现贪心搜索，并与随机子集、按顺序取前 k 句（"照抄"基线）对比；
  2) 枚举全部 C(n,k) 个子集验证贪心的最优性；
  3) 检查边际增益是否递减（覆盖型目标的可加性失败），以及摘要不可照抄。
"""

import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# ---------------- 构造一篇有"模板复用"的文档 ----------------
FUNC = ["the", "report", "says", "that", "data", "shows"]
CONTENT = ["market", "rose", "today", "policy", "rate", "bank",
           "growth", "fell", "investors", "expect", "inflation",
           "export", "profit", "demand", "supply", "cu", "rst", "bond",
           "yield", "euro", "yuan", "oil", "gold", "debt", "credit",
           "retail", "factory", "wage", "jobs", "trade"]


def make_document(n=16, seed=1):
    r = np.random.default_rng(seed)
    sents = []
    for i in range(n):
        # 10/16 的句子带同一个模板前缀，制造"文档内部冗余"
        if i % 8 != 3 and i % 8 != 6:
            s = FUNC[:3] + list(r.choice(FUNC[3:], size=2, replace=False))
        else:
            s = list(r.choice(FUNC, size=3, replace=False))
        s += list(r.choice(CONTENT, size=5, replace=False))
        sents.append(s)
    return sents


def lcs_len(a, b):
    """位并行 LCS（Hyyrö）：用 Python 大整数把 DP 压成 O(len(a)len(b)/机器字)"""
    n = len(a)
    masks = {}
    for i, tok in enumerate(a):
        masks[tok] = masks.get(tok, 0) | (1 << i)
    full = (1 << n) - 1
    V, cnt = full, 0
    for tok in b:
        P = masks.get(tok, 0)
        U = V & P
        nxt = (V + U) | (V & ~P)
        if nxt >> n:
            cnt += 1
            nxt &= full
        V = nxt
    return cnt


doc = make_document()
n = len(doc)
k = n // 4                      # PEGASUS 取 n/4
LEN = [len(s) for s in doc]


def objective(S):
    """选中集合 S 与其余句子拼接文本的 LCS"""
    sel = [doc[i] for i in range(n) if i in S]
    rest = [doc[i] for i in range(n) if i not in S]
    a = [w for s in sel for w in s]
    b = [w for s in rest for w in s]
    return lcs_len(a, b), len(a), len(b)


# ---------------- 贪心搜索 ----------------
S, gains = set(), []
for _ in range(k):
    best, best_gain = None, -1
    base = objective(S)[0]
    for i in range(n):
        if i in S:
            continue
        g = objective(S | {i})[0] - base
        if g > best_gain:
            best, best_gain = i, g
    S.add(best)
    gains.append(best_gain)

greedy_lcs, sum_len, rest_len = objective(S)
greedy_indices = sorted(S)

# ---------------- 枚举全部子集 ----------------
best_all, best_set = -1, None
all_vals = []
for comb in itertools.combinations(range(n), k):
    v = objective(set(comb))[0]
    all_vals.append(v)
    if v > best_all:
        best_all, best_set = v, comb
all_vals = np.array(all_vals)

# ---------------- 基线：随机子集与"照抄前 k 句" ----------------
rand_vals = []
for _ in range(4000):
    idx = rng.choice(n, size=k, replace=False)
    rand_vals.append(objective(set(idx.tolist()))[0])
rand_vals = np.array(rand_vals)
copy_lcs = objective(set(range(k)))[0]

print("=== 贪心挑选 gap sentences（n=%d, k=%d）===" % (n, k))
print("选中句子下标：", greedy_indices)
print("与其余 %d 个 token 的 LCS：%d（摘要长度 %d）" % (rest_len, greedy_lcs, sum_len))
print("LCS / 摘要长度 = %.3f" % (greedy_lcs / sum_len))
print("随机子集：均值 %.2f，标准差 %.2f，最好 %d" % (rand_vals.mean(), rand_vals.std(), rand_vals.max()))
print("照抄前 k 句（连续片段）：LCS = %d" % copy_lcs)
print("枚举 C(%d,%d)=%d 个子集：最优 LCS = %d，贪心 = %d，比值 %.4f"
      % (n, k, len(all_vals), best_all, greedy_lcs, greedy_lcs / best_all))
print("贪心边际增益序列：", gains, "（非增？", all(gains[i] >= gains[i + 1] for i in range(len(gains) - 1)), "）")
run, longest = 1, 1
for a, b in zip(greedy_indices, greedy_indices[1:]):
    run = run + 1 if b == a + 1 else 1
    longest = max(longest, run)
print("选中下标 %s 的最大连续段长度 = %d（k = %d）"
      % (greedy_indices, longest, k))

# ---------------- 可视化 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

axes[0].hist(rand_vals, bins=14, color="#9bb", edgecolor="white",
             label="random subsets (%d draws)" % len(rand_vals))
axes[0].axvline(greedy_lcs, color="crimson", lw=2, label="greedy = %d" % greedy_lcs)
axes[0].axvline(best_all, color="k", ls=":", lw=1.5, label="exhaustive optimum = %d" % best_all)
axes[0].axvline(copy_lcs, color="orange", ls="--", lw=1.5, label="copy first k = %d" % copy_lcs)
axes[0].set_xlabel("LCS(selected, remaining)")
axes[0].set_ylabel("count")
axes[0].set_title("Greedy selection reaches the exhaustive optimum")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3, axis="y")

axes[1].plot(np.arange(1, k + 1), gains, "o-", color="#36c",
             label="marginal LCS gain")
axes[1].axhline(gains[0] / 2, color="gray", ls=":", label="half of first gain")
axes[1].set_xlabel("selection step")
axes[1].set_ylabel("marginal gain of LCS")
axes[1].set_title("Diminishing returns: coverage-like objective")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_02_pegasus_lcs.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_02_pegasus_lcs.png")
