# -*- coding: utf-8 -*-
"""
Transformer 如戏，全靠 Mask：可见集的布尔代数与因果约束
（苏剑林《从语言模型到Seq2Seq：Transformer如戏，全靠Mask》 https://spaces.ac.cn/archives/6933）

把 Attention 的 mask 看成每行一个可见集 V_i = {j : M_ij = 1}。
若要求输出 i 只依赖"某个顺序"下排在 i 之前的 token，则 {V_i} 必须按包含关系
排成一条链（嵌套）。本脚本枚举小规模 mask，数出链式 mask 的个数，并核验
"乱序 mask = 输入置换 + 下三角 mask"的精确恒等式。

运行：python ch05_mask_boolean_algebra.py
"""

import os
import math
import itertools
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

rng = np.random.default_rng(6933)
out_dir = os.path.dirname(os.path.abspath(__file__))
N, D = 6, 8

Wq = rng.normal(size=(D, D)) / np.sqrt(D)
Wk = rng.normal(size=(D, D)) / np.sqrt(D)
Wv = rng.normal(size=(D, D)) / np.sqrt(D)
X = rng.normal(size=(N, D))


def attention(X, mask):
    """mask 为 0/1 矩阵；0 位置加 -inf。"""
    S = X.dot(Wq).dot(X.dot(Wk).T) / np.sqrt(D)
    S = np.where(mask > 0, S, -np.inf)
    S = S - S.max(axis=1, keepdims=True)
    A = np.exp(S)
    A = A / A.sum(axis=1, keepdims=True)
    return A, A.dot(X.dot(Wv))


L = np.tril(np.ones((N, N), dtype=int))
A_causal, _ = attention(X, L)


def perm_matrix(order):
    """order[k] 是生成顺序中第 k 个位置；返回 P，使 (P X)[k] = X[order[k]]。"""
    P = np.zeros((N, N))
    for k, j in enumerate(order):
        P[k, j] = 1.0
    return P


print("=== 乱序 mask 与 输入置换 + 下三角 的恒等性 ===")
max_diff = 0.0
for order in itertools.islice(itertools.permutations(range(N)), 0, 120):
    P = perm_matrix(order)
    Xp = P.dot(X)
    mask_perm = P.T.dot(L).dot(P)
    A_perm, _ = attention(Xp, L)
    A_orig, _ = attention(X, mask_perm)
    max_diff = max(max_diff, np.abs(A_orig - P.T.dot(A_perm).dot(P)).max())
print("120 种顺序下 max|A(X, P^T L P) - P^T A(PX, L) P| = %.3e" % max_diff)

print("\n=== 枚举所有 mask：链式（可按某个顺序做因果分解）的比例 ===")


def is_chain(mask):
    n = mask.shape[0]
    sets = [frozenset(np.flatnonzero(mask[i])) for i in range(n)]
    if any(i not in sets[i] for i in range(n)):
        return False
    order = sorted(range(n), key=lambda i: (len(sets[i]), i))
    for a, b in zip(order, order[1:]):
        if not sets[a].issubset(sets[b]):
            return False
    # 关键：j 在 i 的可见集里，则 j 的整条前缀必须也在 i 的可见集里
    for i in range(n):
        for j in sets[i]:
            if not sets[j].issubset(sets[i]):
                return False
    return True


def count_masks(n):
    total = 2 ** (n * (n - 1))
    chain = 0
    perm = 0
    for bits in range(total):
        mask = np.eye(n, dtype=int)
        k = 0
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if (bits >> k) & 1:
                    mask[i, j] = 1
                k += 1
        if is_chain(mask):
            chain += 1
            sizes = sorted(len(np.flatnonzero(mask[i])) for i in range(n))
            if len(set(sizes)) == n:
                perm += 1
    return total, chain, perm


# Fubini 数（有序集合划分）递推
def fubini(n):
    a = [1]
    for m in range(1, n + 1):
        a.append(sum(math.comb(m, k) * a[m - k] for k in range(1, m + 1)))
    return a


fub = fubini(6)
rows = []
for n in [3, 4]:
    total, chain, perm = count_masks(n)
    rows.append((n, total, chain, perm))
    print("n=%d：总 mask %d，链式 %d（%.2f%%），其中全序 %d（%d!），Fubini=%d"
          % (n, total, chain, 100.0 * chain / total, perm, n, fub[n]))
print("n=5：Fubini=%d，全序 120（=5!）——枚举 2^20 个 mask 的计数由递推给出" % fub[5])

print("\n=== UNILM mask：源块 + 目标前缀，可见集仍是链 ===")
ns, nt = 4, 3
n = ns + nt
M_unilm = np.zeros((n, n), dtype=int)
M_unilm[:ns, :ns] = 1
for t in range(nt):
    row = ns + t
    M_unilm[row, :ns] = 1
    M_unilm[row, ns:row + 1] = 1
sets = [frozenset(np.flatnonzero(M_unilm[i])) for i in range(n)]
sizes = sorted(set(len(s) for s in sets))
chain_flag = True
order = sorted(range(n), key=lambda i: len(sets[i]))
for a, b in zip(order, order[1:]):
    chain_flag = chain_flag and sets[a].issubset(sets[b])
print("可见集大小（去重）= %s，链式 = %s，块数 = %d" % (sizes, chain_flag, len(sizes)))
print("源行可见集大小 = %d，目标行 = %s" % (len(sets[0]), [len(sets[ns + t]) for t in range(nt)]))
X_unilm = rng.normal(size=(n, D))
A_unilm, _ = attention(X_unilm, M_unilm)
print("注意力行和最大偏差 = %.3e" % np.abs(A_unilm.sum(axis=1) - 1).max())

print("\n=== 非链 mask：不存在任何顺序 ===")
M_bad = np.eye(4, dtype=int)
M_bad[0, 1] = 1   # 0 看见 1
M_bad[1, 2] = 1   # 1 看见 2
M_bad[2, 3] = 1   # 2 看见 3
M_bad[3, 0] = 1   # 3 看见 0 —— 成环
print("反例 mask 是链式？ %s" % is_chain(M_bad))
A_bad, _ = attention(X[:4], M_bad)
print("反例行和最大偏差 = %.3e，每行最大权重 = %.6f" % (
    np.abs(A_bad.sum(axis=1) - 1).max(), A_bad.max(axis=1).max()))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

ax = axes[0]
ax.imshow(L, cmap="Blues", vmin=0, vmax=1)
ax.set_title("因果 mask：下三角（含对角）")
ax.set_xlabel("key 位置 j")
ax.set_ylabel("query 位置 i")

ax = axes[1]
order = rng.permutation(N)
P = perm_matrix(order)
mask_perm = P.T.dot(L).dot(P)
ax.imshow(mask_perm, cmap="Blues", vmin=0, vmax=1)
ax.set_title("乱序 mask：P^T L P")
ax.set_xlabel("key 位置 j")
ax.set_ylabel("query 位置 i")

ax = axes[2]
ns_list = [3, 4, 5]
chain_counts = [fub[n] for n in ns_list]
total_counts = [2 ** (n * (n - 1)) for n in ns_list]
idx = np.arange(len(ns_list))
ax.bar(idx - 0.2, total_counts, width=0.4, label="全部 mask", color="#9ecae1")
ax.bar(idx + 0.2, chain_counts, width=0.4, label="链式 mask", color="#08519c")
ax.set_yscale("log")
ax.set_xticks(idx)
ax.set_xticklabels([f"n={n}" for n in ns_list])
ax.set_ylabel("个数（对数轴）")
ax.set_title("链式 mask 只占极小一部分")
ax.legend()
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_05_mask_boolean_algebra.png"), dpi=150)
print("\n图已保存：fig_07_05_mask_boolean_algebra.png")
