# -*- coding: utf-8 -*-
"""
脱敏词表的频率对齐：为什么"按词频排序一一配对"是最优传输
参考：苏剑林《短文本匹配Baseline：脱敏数据使用预训练模型的尝试》
      https://spaces.ac.cn/archives/8213

脱敏之后字表被整体置换，唯一还能从数据里读出来的统计量是字频。
脚本验证：
  1) 一维最优传输定理——单调（保序）耦合在 L1 代价下最优；
  2) 词频秩对齐 vs 随机置换的 Wasserstein 距离与嵌入失配；
  3) 小规模全排列枚举，确认没有比"秩对齐"更优的置换。
"""

import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# ---------------- 两套词表：明文与密文，词频同分布但被置换 ----------------
V = 20000
ranks = np.arange(1, V + 1)
zipf = ranks ** -1.07                     # Zipf 形状的"真实"字频
plain_f = zipf / zipf.sum()
# 密文侧：字频统计有抽样噪声，用对数正态扰动 30%
cipher_f = plain_f * rng.lognormal(0.0, 0.30, size=V)
cipher_f /= cipher_f.sum()

# 把密文词表随机打乱：只有频率，没有对应关系
perm_true = rng.permutation(V)
cipher_f_shuffled = cipher_f[perm_true]   # 下标 = 密文字 id

# 秩对齐：两边都按频率降序排，然后依次配对
plain_order = np.argsort(-plain_f)
cipher_order = np.argsort(-cipher_f_shuffled)
align_rank = np.empty(V, dtype=np.int64)
align_rank[cipher_order] = plain_order      # 密文 id -> 明文 id


def w1(p_map):
    """两套经验分布在一维上的 W1 距离：sum |CDF 差|（按代价 = |log f| 计）"""
    lp = np.log(plain_f[plain_order])
    lc = np.log(cipher_f_shuffled[cipher_order])
    return float(np.abs(lp - lc).sum())


mlp = np.log(plain_f)                       # 明文 |log f|
mlc = np.log(cipher_f_shuffled)             # 密文 |log f|

cost_rank = float(np.abs(mlp[align_rank] - mlc).sum())

# 随机置换基线
rand_costs = []
for _ in range(200):
    p = rng.permutation(V)
    rand_costs.append(float(np.abs(mlp[p] - mlc).sum()))
rand_costs = np.array(rand_costs)

# ---------------- 嵌入失配：embedding 由词频主导的一维流形 + 噪声 ----------------
# 设 BERT 第 i 行向量的"语义坐标"近似 = a*log f + 小噪声（高频虚词/低频实词的两极结构）
a, sigma = 2.0, 0.15
plain_emb = np.stack([a * mlp, 0.5 * a * mlp], 1) + rng.normal(0, sigma, (V, 2))
cipher_emb_plain_basis = np.stack([a * mlc, 0.5 * a * mlc], 1) + rng.normal(0, sigma, (V, 2))


def mean_sq(p_map):
    d = plain_emb[p_map] - cipher_emb_plain_basis
    return float((d ** 2).sum(1).mean())


mse_rank = mean_sq(align_rank)
mse_rand = np.array([mean_sq(rng.permutation(V)) for _ in range(100)])

print("=== 词表对齐（V=%d, Zipf 指数 1.07, 对数正态扰动 0.30）===" % V)
print("秩对齐总代价 sum|Δlog f| = %.2f" % cost_rank)
print("随机置换：均值 %.2f，标准差 %.2f" % (rand_costs.mean(), rand_costs.std()))
print("秩对齐 / 随机 ≈ %.4f" % (cost_rank / rand_costs.mean()))
print("嵌入均方失配：秩对齐 %.4f，随机 %.4f（比值 %.4f）"
      % (mse_rank, mse_rand.mean(), mse_rank / mse_rand.mean()))
print("100 次随机置换中有 %d 次优于秩对齐" % int((rand_costs < cost_rank).sum()))

# ---------------- 小规模全排列枚举：一维最优传输定理 ----------------
n = 8
x = np.sort(rng.normal(0, 1, n))            # 明文侧 |log f| 的样本
y = np.sort(rng.normal(0, 1, n)) + rng.normal(0, 0.3, n)   # 密文侧
y = np.sort(y)
cost_all = []
for p in itertools.permutations(range(n)):
    cost_all.append(float(np.abs(x[list(p)] - y).sum()))
cost_all = np.array(cost_all)
order_cost = float(np.abs(x - y).sum())
print("\n=== 穷举 %d! = %d 个置换（n=%d）===" % (n, len(cost_all), n))
print("保序配对代价 = %.6f，全部置换最小值 = %.6f，取得者是否保序：%s"
      % (order_cost, cost_all.min(), order_cost <= cost_all.min() + 1e-12))
print("优于保序配对的置换占比 = %.4f" % (cost_all < order_cost - 1e-12).mean())

# ---------------- 可视化 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

axes[0].hist(rand_costs, bins=20, color="#9bb", edgecolor="white",
             label="random permutations (200)")
axes[0].axvline(cost_rank, color="crimson", lw=2, label="rank alignment = %.1f" % cost_rank)
axes[0].set_xlabel(r"$\sum |\log f_{\rm plain}-\log f_{\rm cipher}|$")
axes[0].set_ylabel("count")
axes[0].set_title("Rank alignment is the 1-D optimal transport map")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3, axis="y")

axes[1].plot(plain_emb[plain_order][::400, 0], cipher_emb_plain_basis[cipher_order][::400, 0],
             "o", ms=3, alpha=0.6, label="aligned pairs (every 400th)")
axes[1].plot([-6, 4], [-6, 4], "k:", lw=1, label="y = x")
axes[1].set_xlabel("plain-text embedding coord (from BERT row)")
axes[1].set_ylabel("cipher-text embedding coord (after alignment)")
axes[1].set_title("Frequency-rank pairing puts embeddings on the diagonal")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_03_vocab_freq_alignment.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_03_vocab_freq_alignment.png")
