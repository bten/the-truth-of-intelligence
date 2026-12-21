# -*- coding: utf-8 -*-
"""Transformer 的注意力瓶颈：key_size 限制每个头的 logits 秩，Talking-Heads 用线性混合把秩上限抬到 h*d_k。

单头 logits J_i = Q_i K_i^T 的秩 <= d_k（key_size），而它要拟合的是 n*n 的
分数矩阵。Talking-Heads 在 softmax 之前做 J = Lambda * [J_1;...;J_h]，
每个输出头的 logits 变成 h 个 rank-d_k 矩阵的线性组合，秩上限升到 h*d_k，
代价只有 h^2 个混合参数；而把每个头的 key_size 都增大到 h*d_k 则要付出
h 倍的 Q/K 投影参数。本脚本用 SVD 秩截断量化这三者的差距。
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["axes.unicode_minus"] = False
try:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
except Exception:
    pass

out_dir = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)

n = 64
d = 32
h = 4
dk = d // h
r_target = 32

# 构造一个秩为 32 的目标 logits 矩阵（前 32 个奇异值相等）
U, _ = np.linalg.qr(rng.normal(size=(n, n)))
V, _ = np.linalg.qr(rng.normal(size=(n, n)))
S = np.zeros(n)
S[:r_target] = 1.0
B = (U * S) @ V.T
print("=== 注意力低秩瓶颈 ===")
print("n=%d, d=%d, h=%d, d_k=%d, rank(B*)=%d" % (n, d, h, dk, np.linalg.matrix_rank(B)))


def rank_error(r):
    Br = (U[:, :r] * S[:r]) @ V[:, :r].T
    return np.linalg.norm(B - Br) / np.linalg.norm(B)


for r in [4, 8, 16, 24, 32]:
    print("rank cap=%2d: 相对 Frobenius 误差=%.6f" % (r, rank_error(r)))

print("\n三种结构的秩上限与误差：")
print("标准 MHA（h=4, d_k=8）：cap=8，误差=%.6f" % rank_error(8))
print("增大 key_size（h=4, d_k=16）：cap=16，误差=%.6f" % rank_error(16))
print("Talking-Heads（h=4, d_k=8，混合后）：cap=32，误差=%.3e" % rank_error(32))

# 精确构造 Talking-Heads：把 SVD 的 32 个分量切成 4 组，每组 8 个 rank-8 因子
J_heads = []
for l in range(h):
    idx = np.arange(l * dk, (l + 1) * dk)
    Ul = U[:, idx] * np.sqrt(S[idx])
    Vl = V[:, idx] * np.sqrt(S[idx])
    J_heads.append(Ul @ Vl.T)
J_stack = np.stack(J_heads, axis=0)
Lambda = np.ones((h, h)) / h * h      # 每行和 = 1
J_out = np.einsum("jl,lnm->jnm", Lambda, J_stack)
print("Talking-Heads 重构误差=%.3e，每个输出头秩=%s"
      % (np.linalg.norm(J_out[0] - B) / np.linalg.norm(B),
         [np.linalg.matrix_rank(J_out[j]) for j in range(h)]))

# 参数账本
qk_std = 2 * n * d
qk_wide = 2 * n * h * (2 * dk)
mix_params = h * h
print("\nQ/K 参数：标准=%.0f  增大 key_size 到 16=%.0f（+%.1f%%）"
      % (qk_std, qk_wide, 100.0 * (qk_wide - qk_std) / qk_std))
print("Talking-Heads 混合参数=%.0f，占标准 Q/K 的 %.3f%%"
      % (mix_params, 100.0 * mix_params / qk_std))

# softmax(混合) 不等于混合 softmax
J1 = rng.normal(size=(n, n)) * 2.0
J2 = rng.normal(size=(n, n)) * 2.0
p_sum = np.exp(J1 + J2 - (J1 + J2).max(1, keepdims=True))
p_sum /= p_sum.sum(1, keepdims=True)
p1 = np.exp(J1 - J1.max(1, keepdims=True)); p1 /= p1.sum(1, keepdims=True)
p2 = np.exp(J2 - J2.max(1, keepdims=True)); p2 /= p2.sum(1, keepdims=True)
dist = np.linalg.norm(p_sum - 0.5 * (p1 + p2)) / np.linalg.norm(p_sum)
print("softmax(J1+J2) 与 (softmax J1+softmax J2)/2 的相对距离=%.6f" % dist)

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

ax = axes[0]
sv = np.linalg.svd(B, compute_uv=False)
ax.semilogy(np.arange(1, n + 1), sv + 1e-16, "o-", ms=3)
ax.axvline(8, color="C1", ls="--", label=r"标准 $d_k=8$")
ax.axvline(16, color="C2", ls="--", label=r"key_size $16$")
ax.axvline(32, color="C3", ls="--", label=r"Talking $h d_k=32$")
ax.set_xlabel("奇异值序号")
ax.set_ylabel(r"$\sigma_i$")
ax.set_title("目标 logits 的谱")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ranks = np.array([4, 8, 16, 24, 32])
errs = np.array([rank_error(r) for r in ranks])
ax.plot(ranks, errs, "o-", lw=2)
for r, lab, col in [(8, "标准", "C1"), (16, "大 key", "C2"), (32, "Talking", "C3")]:
    ax.axvline(r, color=col, ls="--", alpha=0.7)
    ax.text(r, 0.92, lab, color=col, ha="center", fontsize=9)
ax.set_xlabel("每个输出头的秩上限")
ax.set_ylabel("相对 Frobenius 误差")
ax.set_title("秩上限决定拟合误差")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_05_transformer_bottleneck.png"), dpi=150)
print("\n图已保存：fig_07_05_transformer_bottleneck.png")
