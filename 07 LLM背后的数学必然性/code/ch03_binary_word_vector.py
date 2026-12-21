# -*- coding: utf-8 -*-
"""
二值化词向量：FlyHash 的"高维 + 低激活"到底保住了什么
参考：苏剑林《一个二值化词向量模型，是怎么跟果蝇搭上关系的？》
      https://spaces.ac.cn/archives/8159

FlyHash = 随机二值投影 + WTA（只有 k 个 1，K 远大于输入维数）；
LSH    = 高斯随机投影 + sign（约一半是 1）。
脚本验证：
  1) sign 二值化的保角概率精确等于 1 - arccos(c)/pi；
  2) WTA 码的 1-重合数是余弦的单调函数；
  3) 近重复检索中稀疏码的召回与"存储比特"的账本；
  4) 编码容量 log2 C(K,k) 随 K 增长——低激活是"省突触、不省维度"。
"""

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

D, K, k_act = 64, 256, 12       # 输入维度、码长、激活数（k << K）
N = 400


def unit(A):
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def pair_with_cosine(c, m=300):
    """构造 m 对单位向量，余弦恰好为 c"""
    u = unit(rng.normal(0, 1, (m, D)))
    w = unit(rng.normal(0, 1, (m, D)))
    v = c * u + math.sqrt(1 - c ** 2) * w
    return u, unit(v)


# ---------------- 1) sign 二值化：精确保角概率 ----------------
W_lsh = rng.normal(0, 1 / math.sqrt(D), (D, K))
cs, dev = [], []
for c in np.linspace(-0.95, 0.95, 20):
    u, v = pair_with_cosine(c)
    a = np.mean((u @ W_lsh > 0) == (v @ W_lsh > 0), axis=1)
    cs.append(c)
    dev.append(np.abs(a.mean() - (1 - math.acos(c) / math.pi)))

print("=== sign 二值化（LSH）保角性 ===")
print("20 个余弦档位上，实测一致率与 1-arccos(c)/pi 的最大偏差 = %.4f" % max(dev))

# ---------------- 2) FlyHash：稀疏二值投影 + WTA ----------------
W_fly = (rng.random((D, K)) < 0.10).astype(np.float64)


def wta(A, k):
    idx = np.argpartition(-(A @ W_fly), k, axis=1)[:, :k]
    code = np.zeros((A.shape[0], K), dtype=np.int8)
    for i in range(A.shape[0]):
        code[i, idx[i]] = 1
    return code


def spearman_rho(u, v):
    ru = np.argsort(np.argsort(u)).astype(float)
    rv = np.argsort(np.argsort(v)).astype(float)
    ru -= ru.mean(); rv -= rv.mean()
    return float((ru * rv).sum() / math.sqrt((ru ** 2).sum() * (rv ** 2).sum()))


cos_grid, ov_mean, agree_mean = [], [], []
for c in np.linspace(-0.9, 0.95, 15):
    u, v = pair_with_cosine(c, m=400)
    cu, cv = wta(u, k_act), wta(v, k_act)
    ov = np.array([cu[i] @ cv[i] for i in range(len(u))])
    ag = np.array([np.mean((u[i] @ W_lsh > 0) == (v[i] @ W_lsh > 0)) for i in range(len(u))])
    cos_grid.append(c)
    ov_mean.append(ov.mean())
    agree_mean.append(ag.mean())

print("\n=== WTA 码的 1-重合数（K=%d, k=%d）===" % (K, k_act))
print("余弦与平均重合数的 Spearman 相关 = %.4f" % spearman_rho(np.array(cos_grid), np.array(ov_mean)))
print("余弦 %.1f 时重合 %.2f；余弦 0 时重合 %.2f（随机基线 k^2/K = %.2f）"
      % (cos_grid[-1], ov_mean[-1], ov_mean[np.argmin(np.abs(np.array(cos_grid)))],
         k_act ** 2 / K))

# ---------------- 3) 近重复检索与存储账本 ----------------
X = unit(rng.normal(0, 1, (N, D)))


def noisy(cos):
    Z = unit(rng.normal(0, 1, (N, D)))
    Q = cos * X + math.sqrt(1 - cos ** 2) * Z
    return unit(Q)


def self_recall(code_q, code, signed):
    s1 = ((1 - 2 * code_q) if signed else code_q).astype(np.float64)
    s2 = ((1 - 2 * code) if signed else code).astype(np.float64)
    sim = s1 @ s2.T
    top = np.argsort(-sim, axis=1)[:, :10]
    return float(np.mean([(top[i] == i).any() for i in range(N)]))


code_fly = wta(X, k_act)
res = {}
for c in (0.99, 0.95, 0.90, 0.70):
    Q = noisy(c)
    res[c] = (self_recall(wta(Q, k_act), code_fly, False),
              self_recall((Q @ W_lsh > 0).astype(np.int8), (X @ W_lsh > 0).astype(np.int8), True))

bits_fly = k_act * math.log2(K)
bits_lsh = K
print("\n=== 近重复检索 recall@10（N=%d, 查询余弦见左列）===" % N)
print("FlyHash 存储 %d 个位置索引 = %.0f bit；sign-LSH = %d bit" % (k_act, bits_fly, bits_lsh))
for c, (rf, rl) in res.items():
    print("  cos=%.2f：FlyHash %.3f，sign-LSH %.3f" % (c, rf, rl))

# ---------------- 4) 容量：低激活省的是突触，不是维度 ----------------
def log2_comb(n_, r_):
    return (math.lgamma(n_ + 1) - math.lgamma(r_ + 1) - math.lgamma(n_ - r_ + 1)) / math.log(2)


print("\n=== 稀疏码容量（k=%d）===" % k_act)
cap = {}
for K_ in (64, 128, 256, 512, 1024):
    cap[K_] = log2_comb(K_, k_act)
    print("  K=%4d：log2 C(K,k) = %5.1f bit，每个激活承载 %.2f bit"
          % (K_, cap[K_], cap[K_] / k_act))

# ---------------- 可视化 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

axes[0].plot(cos_grid, ov_mean, "o-", color="#c63", label="WTA shared 1s (k=%d)" % k_act)
axes[0].plot([-1, 1], [k_act ** 2 / K] * 2, "k:", label=r"chance $k^2/K$")
ax2 = axes[0].twinx()
ax2.plot(cos_grid, agree_mean, "s--", color="#36c", ms=4, label="sign-LSH agreement")
ax2.set_ylabel("fraction of agreeing bits", color="#36c")
axes[0].set_xlabel("cosine similarity")
axes[0].set_ylabel("shared 1s", color="#c63")
axes[0].set_title("Both codes are monotone in cosine")
axes[0].legend(fontsize=8, loc="upper left")
axes[0].grid(alpha=0.3)

Ks = np.array(sorted(cap))
axes[1].plot(Ks, [cap[K_] for K_ in Ks], "o-", color="#3a6", label=r"$\log_2\binom{K}{k}$")
axes[1].plot(Ks, Ks / 2.0, "k:", label="dense $K/2$ useful bits (sign)")
axes[1].set_xlabel("code length K (expansion factor)")
axes[1].set_ylabel("information capacity (bits)")
axes[1].set_title("Expansion raises capacity at fixed active count")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_03_binary_word_vector.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_03_binary_word_vector.png")
