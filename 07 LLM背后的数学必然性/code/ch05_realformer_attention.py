"""RealFormer：把残差从特征搬到 Attention 矩阵上。

A_n = Q_n K_n^T / sqrt(d) + A_{n-1},  P_n = softmax(A_n)。
本脚本核验两件事：
1) 对数几率通路是恒等的：dA_L/dA_1 = I，梯度不随深度衰减；
2) softmax 自带归一化，A 的累积不会发散，但会趋于 one-hot，使 softmax 雅可比变小。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(7)
n, d, Lmax = 64, 16, 24
scale = 1.2


def softmax_rows(A):
    A = A - A.max(axis=1, keepdims=True)
    E = np.exp(A)
    return E / E.sum(axis=1, keepdims=True)


# 每层独立的 QK 分数
B = [scale * rng.normal(size=(n, n)) / np.sqrt(d) for _ in range(Lmax)]

A = np.zeros((n, n))
ent, pmax, jnorm, gradnorm = [], [], [], []
R = rng.normal(size=(n, n)) / np.sqrt(n)   # 固定的线性读出
for l, Bl in enumerate(B, start=1):
    A = A + Bl                      # 关键：对数几率残差
    P = softmax_rows(A)
    e = -(P * np.log(P + 1e-300)).sum(axis=1).mean()
    ent.append(e)
    pmax.append(P.max(axis=1).mean())
    jnorm.append((P.max(axis=1) * (1 - P.max(axis=1))).mean())
    # L = <P, R>，且 A_L = A_1 + const，故 dL/dA_1 = J_softmax^T R
    gP = R
    g = P * gP - P * (P * gP).sum(axis=1, keepdims=True)
    gradnorm.append(np.linalg.norm(g))

# 数值核验：扰动第一层分数，最后一层 logits 的变化量恰好相同（dA_L/dA_1 = I）
eps = 1e-6
A1 = B[0].copy()
AL = A1 + sum(B[1:])
A1p = A1.copy()
A1p[0, 0] += eps
ALp = A1p + sum(B[1:])
print(f"数值核验 dA_L/dA_1：扰动 1e-6 引起的变化偏差="
      f"{abs((ALp - AL)[0, 0] - eps):.3e}")
print(f"注意力熵: L=1 {ent[0]:.4f} -> L={Lmax} {ent[-1]:.4f}")
print(f"平均最大注意力权重: L=1 {pmax[0]:.6f} -> L={Lmax} {pmax[-1]:.6f}")
print(f"softmax 雅可比尺度 p(1-p): L=1 {jnorm[0]:.6f} -> L={Lmax} {jnorm[-1]:.6e}")
print(f"到 A_1 的梯度范数: L=1 {gradnorm[0]:.4e} -> L={Lmax} {gradnorm[-1]:.4e}")
rowsum = np.abs(softmax_rows(A).sum(axis=1) - 1).max()
print(f"输出行和最大偏差={rowsum:.3e}，最大输出值={softmax_rows(A).max():.6f}")

# 对照：没有对数几率残差时，第一层对最后一层 logits 的直接影响为 0
print("无残差对照: dA_L/dA_1 = 0（第一层没有直通路径）")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
ax.plot(range(1, Lmax + 1), ent, "o-")
ax.set_xlabel("layer")
ax.set_ylabel("attention entropy (nats)")
ax.set_title("Residual logits sharpen attention")
ax.grid(alpha=0.3)

ax = axes[1]
ax.semilogy(range(1, Lmax + 1), jnorm, "s-", label="mean p(1-p)")
ax.semilogy(range(1, Lmax + 1), gradnorm, "o-", label=r"$\|\partial L/\partial A_1\|$")
ax.set_xlabel("layer")
ax.set_title("Softmax Jacobian shrinks as $A$ grows")
ax.legend()
ax.grid(alpha=0.3, which="both")

ax = axes[2]
im = ax.imshow(softmax_rows(A), cmap="magma")
ax.set_title("Attention at last layer")
fig.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig("fig_07_05_realformer_attention.png", dpi=150, bbox_inches="tight")
print("saved fig_07_05_realformer_attention.png")
