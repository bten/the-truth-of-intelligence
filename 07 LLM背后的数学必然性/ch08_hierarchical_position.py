# -*- coding: utf-8 -*-
"""
层次分解位置编码：用 n 个训练好的绝对位置向量表示 n^2 个位置
参考：苏剑林《层次分解位置编码，让BERT可以处理超长文本》
      https://spaces.ac.cn/archives/7947

构造：
    q_{(i-1)n+j} = alpha * u_i + (1-alpha) * u_j
要求在 k <= n 时 q_k = p_k，由此反解
    u_i = (p_i - alpha * p_1) / (1 - alpha)
并得到闭式
    q_{ij} = [alpha * p_i + (1-alpha) * p_j - alpha * p_1] / (1-alpha)

脚本验证：
  1) 前 n 个位置与训练编码严格兼容；
  2) 闭式与定义式一致，且仿射系数之和为 1；
  3) i 方向与 j 方向的步长比恰为 alpha/(1-alpha)；
  4) alpha=0.5 时 q_{ij}=q_{ji}，对称性导致 (i,j) 与 (j,i) 不可区分；
  5) 可表示位置数从 n 扩到 n^2，参数量不变。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(20201204)

n, d = 128, 32
# 模拟 BERT 训练出来的绝对位置编码：用平滑随机游走代替真实权重
P = np.cumsum(rng.standard_normal((n, d)) * 0.15, axis=0)
P -= P.mean(axis=0)


def build_codes(P, alpha):
    """按层次分解构造 n^2 个位置编码，返回 (Q, U)"""
    n = P.shape[0]
    p1 = P[0]
    U = (P - alpha * p1) / (1.0 - alpha)
    I = np.repeat(np.arange(n), n)
    J = np.tile(np.arange(n), n)
    Q = alpha * U[I] + (1.0 - alpha) * U[J]
    return Q, U


alpha = 0.4
Q, U = build_codes(P, alpha)

# 1) 兼容性：前 n 个位置必须等于训练好的 p_k
err_compat = np.abs(Q[:n] - P).max()

# 2) 闭式表达
I = np.repeat(np.arange(n), n)
J = np.tile(np.arange(n), n)
Q_closed = (alpha * P[I] + (1.0 - alpha) * P[J] - alpha * P[0]) / (1.0 - alpha)
err_closed = np.abs(Q - Q_closed).max()

# 仿射系数 alpha/(1-alpha) + 1 - alpha/(1-alpha) = 1
coef_sum = alpha / (1.0 - alpha) + 1.0 - alpha / (1.0 - alpha)
err_coef = abs(coef_sum - 1.0)

# 3) i 方向 / j 方向步长
# j 方向：固定 i，j -> j+1。由 (1-alpha)u_j = p_j - alpha*p_1，步长就是 p_{j+1}-p_j
d_j = np.linalg.norm(np.diff(P, axis=0), axis=1)          # 长度 n-1
# i 方向：固定 j，i -> i+1。步长是 alpha * (u_{i+1}-u_i)
d_i = alpha * np.linalg.norm(np.diff(U, axis=0), axis=1)  # 长度 n-1
ratio = d_i.mean() / d_j.mean()
theory_ratio = alpha / (1.0 - alpha)


def symmetry_gap(alpha):
    """mean_{i<j} ||q_{ij} - q_{ji}||"""
    Qa, _ = build_codes(P, alpha)
    gaps = []
    for i in range(0, n, 4):
        for j in range(0, n, 4):
            if i != j:
                gaps.append(np.linalg.norm(Qa[i * n + j] - Qa[j * n + i]))
    return float(np.mean(gaps))


# 4) alpha 扫描
alphas = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
ratios, gaps = [], []
for a in alphas:
    Qa, Ua = build_codes(P, a)
    dj = np.linalg.norm(np.diff(P, axis=0), axis=1)
    di = a * np.linalg.norm(np.diff(Ua, axis=0), axis=1)
    ratios.append(di.mean() / dj.mean())
    gaps.append(symmetry_gap(a))

sym_05 = max(symmetry_gap(0.5), 1e-30)
sym_04 = symmetry_gap(0.4)

print("=== 层次分解位置编码（n=%d, d=%d, alpha=%.2f）===" % (n, d, alpha))
print("前 n 个位置与训练编码的最大偏差：%.3e" % err_compat)
print("闭式与定义式的最大偏差：%.3e" % err_closed)
print("仿射系数之和与 1 的偏差：%.3e" % err_coef)
print("i 方向平均步长：%.6f；j 方向平均步长：%.6f" % (d_i.mean(), d_j.mean()))
print("步长比 i/j：%.6f；理论 alpha/(1-alpha)=%.6f" % (ratio, theory_ratio))
print("\nalpha    i/j 步长比   理论值     对称间距 ||q_ij-q_ji||")
for a, r, g in zip(alphas, ratios, gaps):
    print("  %.1f    %.6f     %.6f    %.6e" % (a, r, a / (1 - a), g))
print("\n可表示位置数 n^2 = %d（n=512 时为 %d）" % (n * n, 512 * 512))
print("位置编码参数量仍为 n*d = %d" % (n * d))

# ---------------- 可视化 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

axes[0].plot(np.arange(n - 1), d_j, lw=1.6, label="j-direction: $q_{i,j}\\to q_{i,j+1}$")
axes[0].plot(np.arange(n - 1), d_i, lw=1.6, label="i-direction: $q_{i,j}\\to q_{i+1,j}$")
axes[0].set_xlabel("index within direction")
axes[0].set_ylabel("Euclidean step length")
axes[0].set_title(r"$\alpha=0.4$: i-step / j-step $=\alpha/(1-\alpha)=2/3$")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)

axes[1].plot(alphas, ratios, "o-", color="#2a6", label="measured ratio")
axes[1].plot(alphas, alphas / (1 - alphas), "--", color="#c33",
             label=r"theory $\alpha/(1-\alpha)$")
axes[1].axvline(0.5, color="gray", ls=":", lw=1)
axes[1].text(0.505, 0.35, r"$\alpha=0.5$: $q_{ij}=q_{ji}$", fontsize=8, rotation=90)
axes[1].set_xlabel(r"$\alpha$")
axes[1].set_ylabel("i-step / j-step")
axes[1].set_title("direction trade-off: large $\\alpha$ favours the i-index")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig_07_04_hierarchical_position.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_04_hierarchical_position.png")
