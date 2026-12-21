# -*- coding: utf-8 -*-
"""
InfoMap：把聚类写成随机游走的最短编码
（苏剑林《最小熵原理（五）："层层递进"之社区发现与聚类》 https://spaces.ac.cn/archives/7006）

InfoMap 把图上的社区发现问题写成"压缩随机游走序列"：
  - 以转移概率 P 在图上随机游走，得到节点序列；
  - 用两层编码描述它：模块编号一套码，模块内部节点 + 终止符另一套码；
  - 目标是最小化平均编码长度（Map Equation）

    L(M) = q_out H(Q) + sum_i p_i_in H(P_i),

其中 q_out 是"离开某模块"的总概率，p_i_in 是模块 i 的访问概率加终止符概率，
H(Q) 是模块编号的熵，H(P_i) 是模块 i 内部的熵，全部以 2 为底即比特。
本脚本在小规模随机块模型上核验目标函数、贪心搜索与"为什么必须分模块"。
运行：python ch16_infomap.py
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

rng = np.random.default_rng(7006)
out_dir = os.path.dirname(os.path.abspath(__file__))

K_TRUE, PER = 4, 20
n = K_TRUE * PER
TAU = 0.15
true_mem = np.repeat(np.arange(K_TRUE), PER)

# 随机块模型：同一社区内连边概率高，社区间极低
A = np.zeros((n, n))
for i in range(n):
    for j in range(i + 1, n):
        p_edge = 0.55 if true_mem[i] == true_mem[j] else 0.012
        if rng.random() < p_edge:
            A[i, j] = A[j, i] = 1.0
deg = A.sum(axis=1)
P = A / deg[:, None]
Q = (1 - TAU) * P + TAU / n

# 平稳分布：幂迭代
p = np.full(n, 1.0 / n)
for _ in range(2000):
    p = p @ Q
p /= p.sum()


def code_length(mem, detail=False):
    """Map Equation 的平均编码长度（比特）。"""
    labels, inv = np.unique(mem, return_inverse=True)
    K = len(labels)
    M = np.zeros((n, K))
    M[np.arange(n), inv] = 1.0
    F = p[:, None] * Q
    S = M.T @ F @ M                      # S[i,j]：模块 i 流向模块 j 的总概率
    q_out = S.sum(axis=1) - np.diag(S)   # 离开模块 i 的概率
    q_tot = q_out.sum()
    p_mod = np.bincount(inv, weights=p, minlength=K)
    p_in = q_out + p_mod
    eps = 1e-15
    nz = q_out > eps
    H_Q = -np.sum((q_out[nz] / q_tot) * np.log2(q_out[nz] / q_tot)) if q_tot > eps else 0.0
    plogp = np.bincount(inv, weights=p * np.log2(p + eps), minlength=K)
    inner = np.zeros(K)
    inner[nz] = -(q_out[nz] / p_in[nz]) * np.log2(q_out[nz] / p_in[nz])
    inner -= (plogp - p_mod * np.log2(p_in)) / p_in
    L = q_tot * H_Q + np.sum(p_in * inner)
    if detail:
        return L, q_tot * H_Q, np.sum(p_in * inner), q_tot, p_in, q_out
    return L


def greedy(mem, max_pass=40):
    mem = mem.copy()
    neigh = [np.where(A[i] > 0)[0] for i in range(n)]
    best = code_length(mem)
    for _ in range(max_pass):
        improved = False
        for a in rng.permutation(n):
            cur = mem[a]
            cands = {cur} | {int(mem[b]) for b in neigh[a]}
            local_best, local_mem = best, cur
            old = mem[a]
            for c in cands:
                if c == cur:
                    continue
                mem[a] = c
                val = code_length(mem)
                if val < local_best - 1e-12:
                    local_best, local_mem = val, c
            mem[a] = local_mem
            if local_mem != old:
                best = local_best
                improved = True
        if not improved:
            break
    return mem, best


def pair_accuracy(pred, truth):
    same_pred = pred[:, None] == pred[None, :]
    same_true = truth[:, None] == truth[None, :]
    iu = np.triu_indices(n, 1)
    return np.mean(same_pred[iu] == same_true[iu])


one = np.zeros(n, dtype=int)
rand_mem = rng.integers(0, K_TRUE, size=n)
split_mem = true_mem * 2 + (np.arange(n) % PER >= PER // 2)
merge_mem = true_mem // 2

L_one = code_length(one)
L_true = code_length(true_mem)
L_rand = code_length(rand_mem)
L_split = code_length(split_mem)
L_merge = code_length(merge_mem)

greedy_mem, L_greedy = greedy(np.arange(n))
acc = pair_accuracy(greedy_mem, true_mem)
L_detail, mod_term, in_term, q_tot, p_in, q_out = code_length(true_mem, detail=True)

print("=== 平稳分布 ===")
print("sum(p) = %.12f，min = %.6f，max = %.6f，均匀值 %.6f"
      % (p.sum(), p.min(), p.max(), 1.0 / n))
print("穿越概率 tau = %.2f" % TAU)

print("\n=== 不同划分的编码长度（比特 / 步） ===")
print("单模块            L = %.6f" % L_one)
print("合并成 2 模块     L = %.6f" % L_merge)
print("真实 4 社区       L = %.6f" % L_true)
print("每个社区再劈两半  L = %.6f" % L_split)
print("随机 4 划分       L = %.6f" % L_rand)
print("贪心搜索          L = %.6f，找到 %d 个模块，成对一致率 %.6f"
      % (L_greedy, len(np.unique(greedy_mem)), acc))

print("\n=== 真实划分的熵分解 ===")
print("离开模块的总概率 q_out = %.6f" % q_tot)
print("模块编号项 q_out*H(Q) = %.6f 比特" % mod_term)
print("模块内部项 sum p_i H(P_i) = %.6f 比特" % in_term)
print("两项之和 = %.6f 比特" % (mod_term + in_term))

print("\n=== 贪心 vs 真实 ===")
print("贪心划分的社区大小 = " + ", ".join(
    str(x) for x in np.bincount(np.unique(greedy_mem, return_inverse=True)[1])))
print("贪心成对一致率 = %.6f" % acc)

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

ax = axes[0]
order = np.argsort(true_mem, kind="stable")
im = ax.imshow(A[np.ix_(order, order)], cmap="Greys", interpolation="nearest")
ax.set_title("随机块模型邻接矩阵（按真实社区排序）")
ax.set_xlabel("节点")
ax.set_ylabel("节点")
plt.colorbar(im, ax=ax, fraction=0.046)

ax = axes[1]
names = ["1 模块", "2 模块", "真实 4", "真实 8", "随机 4", "贪心"]
vals = [L_one, L_merge, L_true, L_split, L_rand, L_greedy]
colors = ["#BBBBBB", "#DD8452", "#55A868", "#4C72B0", "#C44E52", "#8172B3"]
ax.bar(range(len(vals)), vals, color=colors)
ax.set_xticks(range(len(vals)))
ax.set_xticklabels(names, rotation=20)
ax.set_ylabel("平均编码长度（比特）")
ax.set_title("Map Equation 在真实社区处取最小")
ax.grid(alpha=0.3, axis="y")

ax = axes[2]
ax.bar([0, 1], [mod_term, in_term], color=["#4C72B0", "#DD8452"])
ax.set_xticks([0, 1])
ax.set_xticklabels(["模块编号项\n$q_{out}H(Q)$", "模块内部项\n$\\sum p_i H(P_i)$"])
ax.set_ylabel("比特")
ax.set_title("真实划分的两项熵（总长 %.3f 比特）" % L_true)
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_04_16_infomap.png"), dpi=150)
print("\n图已保存：fig_04_16_infomap.png")
