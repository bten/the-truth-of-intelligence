# -*- coding: utf-8 -*-
"""
Seq2Seq 重复解码的定量分析：重复率 R 由 P⊙P 的谱半径决定
参考：苏剑林《Seq2Seq重复解码现象的理论分析尝试》
      https://spaces.ac.cn/archives/8128

二元解码器是转移矩阵 P。长度 k 的重复子序列概率为 Tr((P⊙P)^k)，
于是总重复率 R = sum_k Tr((P⊙P)^k) = sum_i λ_i/(1-λ_i)，
λ_i 是 P⊙P 的特征值。脚本验证：
  1) 级数展开与特征值闭式解一致；
  2) 上界 n λ_1/(1-λ_1) 与 Frobenius 介值界；
  3) 贪心解码（每行 one-hot）使 λ_1 -> 1，R 发散；
  4) 行分布越尖，R 越大；合并"忐忑"型词对能降低 R。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

n = 60


def make_P(alpha=0.15, s=6, peek=0.7, seed=0):
    """每行只有 s 个候选后继，其中一个占大头；另设 5 个近确定性词对"""
    r = np.random.default_rng(seed)
    P = np.zeros((n, n))
    for i in range(n):
        supp = r.choice(n, size=s, replace=False)
        w = r.dirichlet(np.full(s, alpha))
        w = (1 - peek) * w + peek * (np.arange(s) == 0)
        P[i, supp] = w
    for i in (3, 11, 24, 37, 52):        # 忐->忑、矩->阵 一类的强搭配
        P[i] = 0
        P[i, (i * 7 + 5) % n] = 0.98
        P[i, (i * 7 + 9) % n] = 0.02
    return P


def R_of(P):
    """R = sum_i λ_i/(1-λ_i)，λ_i 为 P⊙P 的特征值；|λ|>=1 时记为 inf"""
    M = P * P
    lam = np.linalg.eigvals(M)
    if np.max(np.abs(lam)) >= 1 - 1e-12:
        return float("inf"), float(np.max(np.abs(lam)))
    R = float(np.sum(lam / (1 - lam)).real)
    return R, float(np.max(np.abs(lam)))


P = make_P()
R, lam1 = R_of(P)
print("=== 二元解码器（n=%d）===" % n)
print("R = sum λ/(1-λ) = %.4f，λ_1(P⊙P) = %.6f" % (R, lam1))

partial = 0.0
M = P * P
for k in range(1, 201):
    partial += np.trace(np.linalg.matrix_power(M, k))
print("直接求和 k=1..200 的 Tr((P⊙P)^k) = %.6f（与闭式差 %.2e）"
      % (partial, abs(partial - R)))
print("上界 n λ_1/(1-λ_1) = %.2f，实际 R / 上界 = %.4f"
      % (n * lam1 / (1 - lam1), R / (n * lam1 / (1 - lam1))))
row = M.sum(1)
print("Frobenius 界：min 行和 %.6f <= λ_1 %.6f <= max 行和 %.6f"
      % (row.min(), lam1, row.max()))

# ---------------- 截断解码 ----------------
def truncate(P, kk):
    Q = np.zeros_like(P)
    idx = np.argsort(-P, axis=1)[:, :kk]
    for i in range(P.shape[0]):
        Q[i, idx[i]] = P[i, idx[i]]
    Q /= Q.sum(1, keepdims=True)
    return Q


print("\n=== 不同解码算法的重复率 ===")
for kk in (n, 6, 3, 2, 1):
    Q = truncate(P, kk)
    Rk, l1 = R_of(Q)
    if np.isinf(Rk):
        print("  top-%2d（ζ=%.3f）：λ_1 = %.6f，R 发散（周期链，级数不收敛）"
              % (kk, kk / n, l1))
    else:
        print("  top-%2d（ζ=%.3f）：λ_1 = %.6f，R = %.3f" % (kk, kk / n, l1, Rk))

# ---------------- 温度平滑：行越平坦，R 越小 ----------------
def temper(P, T):
    Q = np.power(P, 1.0 / T)
    return Q / Q.sum(1, keepdims=True)


Ts = [0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0]
print("\n=== 行分布平滑（P_T ∝ P^{1/T}）===")
for T in Ts:
    RT, l1 = R_of(temper(P, T))
    print("  T=%.1f：λ_1 = %.4f，R = %.3f" % (T, l1, RT))

# ---------------- 合并近确定性词对 ----------------
def merge_pair(P, a, b):
    """把词 a 合并进词 b：a 出的边重定向到 b，b 继承两行"""
    keep = [i for i in range(P.shape[0]) if i != a]
    pos = {old: new for new, old in enumerate(keep)}
    Q = np.zeros((len(keep), len(keep)))
    for i in keep:
        for j in keep:
            Q[pos[i], pos[j]] = P[i, j]
    bi = pos[b]
    for i in keep:
        Q[pos[i], bi] += P[i, a]
    for i in keep:
        Q[pos[i]] /= Q[pos[i]].sum()
    return Q


Pm = P.copy()
for i in (3, 11, 24, 37, 52):
    a = i
    b = int(np.argmax(Pm[a]))
    if a < Pm.shape[0]:
        Pm = merge_pair(Pm, a, b)
Rm, _ = R_of(Pm)
print("\n=== 合并 5 对近确定性词（Rebalanced Encoding）===")
print("合并前 n=%d，R = %.4f；合并后 n=%d，R = %.4f，下降 %.1f%%"
      % (n, R, Pm.shape[0], Rm, 100 * (R - Rm) / R))

# ---------------- 可视化 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

Rs = [R_of(temper(P, T))[0] for T in Ts]
axes[0].plot(Ts, Rs, "o-", color="#c63")
axes[0].axvline(1.0, color="gray", ls=":", label="original decoder")
axes[0].set_xlabel("temperature T  (P_T ∝ P^(1/T))")
axes[0].set_ylabel("repetition rate R")
axes[0].set_title("Flat rows -> small λ1 -> small R")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

axes[1].hist(row, bins=18, color="#8ab", edgecolor="white")
axes[1].axvline(1.0 / n, color="k", ls=":", label=r"$1/n$ (uniform row)")
axes[1].set_xlabel(r"$\sum_j P_{ij}^2$  (row-wise squared mass)")
axes[1].set_ylabel("count")
axes[1].set_title(r"$\lambda_1(P\odot P)$ lies between min and max row mass")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_07_18_repetition_decoding.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_18_repetition_decoding.png")
