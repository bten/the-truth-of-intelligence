# -*- coding: utf-8 -*-
"""
位置编码的统一账本：四种方案其实是对同一个四展开式的不同取舍
参考：苏剑林《让研究人员绞尽脑汁的Transformer位置编码》
      https://spaces.ac.cn/archives/8130

带绝对位置编码时
  q_i k_j^T = x_i A x_j^T + x_i A p_j^T + p_i A x_j^T + p_i A p_j^T   (A = W_Q W_K^T)
T5   ：删掉第 2、3 项，把第 4 项换成可学习标量偏置 beta_{i,j}（分桶）；
DeBERTa：删掉第 4 项，把第 2、3 项换成 R_{i-j}；
经典式：只把第 2 项里的 p_j 换成 R_{i-j}，第 3 项丢掉。
脚本验证：
  1) 正弦编码满足 p_{k+Δ} = M_Δ p_k（旋转），且 p_i^T p_j 只依赖 i-j；
  2) 四项在注意力 logits 中的能量占比；
  3) 分桶把 n 个相对位置压到对数级别的桶数。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

n, d = 64, 32
half = d // 2


def sinusoidal(n_, d_, base=10000.0):
    pos = np.arange(n_)[:, None]
    i = np.arange(half)[None, :]
    w = base ** (-2.0 * i / d_)
    ang = pos * w
    P = np.zeros((n_, d_))
    P[:, 0::2] = np.sin(ang)
    P[:, 1::2] = np.cos(ang)
    return P, w.ravel()


P, w = sinusoidal(n, d)

# ---------- 1) 平移 = 旋转 ----------
M = np.zeros((d, d))
for c in range(half):
    th = w[c]
    M[2 * c, 2 * c] = M[2 * c + 1, 2 * c + 1] = np.cos(th)
    M[2 * c, 2 * c + 1] = -np.sin(th)
    M[2 * c + 1, 2 * c] = np.sin(th)
err_shift = np.abs(P[1:] - P[:-1] @ M).max()
print("=== 正弦编码的平移结构 ===")
print("||p_{k+1} - M_1 p_k||_max = %.2e（同一个 M_1 对所有 k 成立）" % err_shift)

dot = P @ P.T                       # n x n，只应依赖 i-j
dev = 0.0
for dd in range(n):
    vals = np.array([dot[i, i + dd] for i in range(n - dd)])
    dev = max(dev, vals.max() - vals.min())
print("p_i·p_j 在同一 |i-j| 上的最大波动 = %.2e（即 p_i·p_j 只是 i-j 的函数）" % dev)

# ---------- 2) 四项的能量占比 ----------
WQ = rng.standard_normal((d, d)) / np.sqrt(d)
WK = rng.standard_normal((d, d)) / np.sqrt(d)
A = WQ @ WK.T
X = rng.standard_normal((n, d)) / np.sqrt(d)

term1 = X @ A @ X.T
term2 = X @ A @ P.T
term3 = P @ A @ X.T
term4 = P @ A @ P.T
tot = (term1 ** 2 + term2 ** 2 + term3 ** 2 + term4 ** 2)
shares = [(t ** 2).sum() / tot.sum() for t in (term1, term2, term3, term4)]
print("\n=== 四项在 q_i k_j^T 中的能量占比（随机初始化）===")
for name, s in zip(["输入-输入", "输入-位置", "位置-输入", "位置-位置"], shares):
    print("  %s：%.1f%%" % (name, 100 * s))
print("T5 丢掉的两项合计 %.1f%%，DeBERTa 丢掉的那一项占 %.1f%%"
      % (100 * (shares[1] + shares[2]), 100 * shares[3]))

# 位置项的秩：p_i^T p_j 由 d/2 个频率的 cos 组成
ranks = [np.linalg.matrix_rank(t, tol=1e-10) for t in (term1, term2, term3, term4)]
print("四项矩阵的秩：", ranks, "（term4 的秩不超过 d = %d）" % d)

# ---------- 3) T5 分桶 ----------
def t5_bucket(rel, num_buckets=32, max_exact=8):
    """T5 式：近处逐位、远处对数分桶"""
    sign = -1 if rel < 0 else 1
    a = abs(rel)
    if a < max_exact:
        idx = a
    else:
        idx = max_exact + int(np.log(a / max_exact) / np.log(2.0))
        idx = min(idx, num_buckets // 2 - 1)
    return sign * idx


rels = np.arange(0, 200)
buckets = np.array([t5_bucket(r) for r in rels])
n_buckets_pos = len(set(buckets))
print("\n=== T5 相对位置分桶 ===")
print("相对距离 0~199 共 %d 个取值，被映射到 %d 个桶" % (len(rels), n_buckets_pos))
print("前 12 个距离的桶编号：", buckets[:12].tolist())
print("距离 8/16/32/64/128 的桶编号：", [int(t5_bucket(x)) for x in (8, 16, 32, 64, 128)])
print("距离 128 与 199 的桶编号：%d vs %d（>=128 全部裁剪到同一个桶）"
      % (t5_bucket(128), t5_bucket(199)))

# beta_{i,j} 只是一张 32 行的查表，参数量与 n^2 无关
B = np.array([[t5_bucket(i - j) for j in range(n)] for i in range(n)])


def numeric_rank(Amat, tol=1e-8):
    s = np.linalg.svd(Amat, compute_uv=False)
    return int((s > tol * s[0]).sum())


print("分桶偏置矩阵 beta 只有 %d 个不同取值，而 n^2 = %d 个元素"
      % (len(set(B.ravel())), n * n))
print("位置-位置项 p_i^T p_j 的数值秩 = %d（上限 d = %d）"
      % (numeric_rank(term4, 1e-10), d))

# ---------- 可视化 ----------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

axes[0].imshow(dot, cmap="RdBu_r", aspect="auto")
axes[0].set_title(r"$\mathbf{p}_i^\top\mathbf{p}_j=\sum_c\cos((i-j)\omega_c)$")
axes[0].set_xlabel("j")
axes[0].set_ylabel("i")
cb = plt.colorbar(axes[0].images[0], ax=axes[0])
cb.set_label("inner product", fontsize=8)

axes[1].bar(["x-x", "x-p", "p-x", "p-p"], [100 * s for s in shares],
            color=["#467", "#8ab", "#8ab", "#a44"])
axes[1].set_ylabel("share of squared logits (%)")
axes[1].set_title("T5 drops x-p, p-x; DeBERTa drops p-p")
axes[1].grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_07_04_position_encoding_zoo.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_04_position_encoding_zoo.png")
