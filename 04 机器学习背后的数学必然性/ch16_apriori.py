# -*- coding: utf-8 -*-
"""Apriori：频繁项集的先验剪枝为什么是精确的。

支持度满足单调性：A ⊆ B => supp(A) >= supp(B)。
因此一个 k 项集若含非频繁的 (k-1) 子集，它本身必然不频繁——可以直接删掉，
这就是 Apriori 的"先验"剪枝。本脚本与 2^m 的暴力枚举逐项对照。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from itertools import combinations

np.random.seed(31)

ITEMS = list("ABCDEFGHIJK")
m = len(ITEMS)
N = 1000
MIN_SUP = 0.10

PLANTED = [
    ([0, 1, 2], 0.35),
    ([3, 4], 0.40),
    ([5, 6, 7], 0.30),
    ([8, 9], 0.25),
    ([8, 10], 0.25),
]

D = np.zeros((N, m), dtype=bool)
for i in range(N):
    for itemset, p in PLANTED:
        if np.random.random() < p:
            D[i, itemset] = True
    if np.random.random() < 0.30:          # 随机噪声
        for j in range(m):
            if np.random.random() < 0.05:
                D[i, j] = True


def ids_of(itemset):
    return [ITEMS.index(t) for t in itemset]


def support(itemset, counter=None):
    if counter is not None:
        counter[0] += 1
    if not itemset:
        return 1.0
    return float(D[:, ids_of(itemset)].all(axis=1).mean())


eval_counter = [0]

# ---------- Apriori ----------
freq_sets = {}
level = [t for t in [(x,) for x in ITEMS] if support(t, eval_counter) >= MIN_SUP]
freq_sets.update({t: support(t) for t in level})
stats = []

k = 1
while level:
    cand = set()
    for a, b in combinations(sorted(level), 2):
        if a[:-1] == b[:-1]:
            cand.add(a + (b[-1],))
    cand = sorted(cand)
    # 先验剪枝：所有 (k-1) 子集都必须在频繁集里
    pruned = [c for c in cand if any(tuple(s) for s in combinations(c, k)
                                     if tuple(s) not in freq_sets)]
    kept = [c for c in cand if c not in set(pruned)]
    freq = []
    for c in kept:
        s = support(c, eval_counter)
        if s >= MIN_SUP:
            freq.append(c)
            freq_sets[c] = s
    stats.append((k + 1, len(cand), len(pruned), len(freq)))
    level = freq
    k += 1

# ---------- 暴力枚举 ----------
brute = {}
brute_support = {}
for r in range(1, m + 1):
    for c in combinations(ITEMS, r):
        s = support(c)
        brute_support[c] = s
        if s >= MIN_SUP:
            brute[c] = s

same = set(freq_sets) == set(brute)
max_sup_diff = max(abs(freq_sets[c] - brute[c]) for c in brute) if brute else 0.0

# 单调性：A ⊆ B => supp(A) >= supp(B)
keys = list(brute_support)
viol = 0
for A in keys:
    sa = brute_support[A]
    setA = set(A)
    for B in keys:
        if len(B) > len(A) and setA.issubset(set(B)):
            if sa + 1e-15 < brute_support[B]:
                viol += 1

# 关联规则置信度
best = (-1, None, None)
for F, sF in freq_sets.items():
    if len(F) < 2:
        continue
    for x in F:
        A = tuple(t for t in F if t != x)
        conf = sF / freq_sets[A]
        if conf > best[0]:
            best = (conf, A, x)

fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
if stats:
    lv = [s[0] for s in stats]
    axes[0].bar(np.array(lv) - 0.25, [s[1] for s in stats], width=0.25, label="generated")
    axes[0].bar(np.array(lv), [s[2] for s in stats], width=0.25, label="pruned")
    axes[0].bar(np.array(lv) + 0.25, [s[3] for s in stats], width=0.25, label="frequent")
    axes[0].set_xlabel("itemset size"); axes[0].set_ylabel("count")
    axes[0].set_title("Apriori level by level"); axes[0].legend(fontsize=8)

sups = np.array(list(brute_support.values()))
axes[1].hist(sups, bins=25, color="#4c72b0")
axes[1].axvline(MIN_SUP, color="r", ls="--", label="min_support")
axes[1].set_xlabel("support"); axes[1].set_ylabel("number of itemsets")
axes[1].set_title("support distribution"); axes[1].legend(fontsize=8)

sizes = np.array([len(c) for c in brute_support])
axes[2].scatter(sizes + np.random.uniform(-0.15, 0.15, len(sizes)), sups, s=8, alpha=0.6)
axes[2].axhline(MIN_SUP, color="r", ls="--")
axes[2].set_xlabel("itemset size"); axes[2].set_ylabel("support")
axes[2].set_title("support is anti-monotone")

plt.tight_layout()
plt.savefig("fig_04_16_apriori.png", dpi=150, bbox_inches="tight")
plt.close()

print("transactions =", N, " items =", m, " min_support =", MIN_SUP)
print("frequent itemsets =", len(freq_sets), " brute force =", len(brute), " identical =", same)
print("levels (size, generated, pruned, frequent) =", stats)
print("support evaluations: Apriori =", eval_counter[0], " brute =", 2 ** m - 1)
print("max support abs diff = %.3e" % max_sup_diff)
print("monotonicity violations =", viol)
print("max confidence = %.6f, rule %s -> %s" % best)
print("planted supports:", {tuple(ITEMS[i] for i in s): round(support(tuple(ITEMS[i] for i in s)), 6)
                            for s, _ in PLANTED})
