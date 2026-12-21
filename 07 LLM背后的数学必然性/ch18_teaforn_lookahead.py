"""TeaForN：把 decoder 迭代 N 遍，teacher forcing 为什么就"看得远"了。

迭代定义（M 为 decoder 块，E 为嵌入）：
    h^(1) = M(E(s)),   h^(i)_t = M([e_0, h^(i-1)_{1..t-1}])_t
    loss  = -sum_t sum_{i=1..N} lambda_i log p^(i)_t[w_t]
解码时只用 h^(1)。于是：
  * 参数不变（M 共享），但训练时的前向次数与反传深度都乘 N；
  * 第 i 项的输入前缀里有 i-1 个位置是"模型自己的输出"，监督分布向解码分布靠拢；
  * 第 i 项对 M 的梯度尺度按 sum_{k<=i} rho^{i-k} 累积（rho 为输入雅可比的谱半径），
    故 N 与权重 lambda_i 都必须受控，不能简单取常数。
本脚本量化这四件事。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

L = 20          # 目标长度
N = 5           # 迭代次数
eps = 0.05      # 单步解码出错概率

# ---------- 1. 成本账本 ----------
print("params ratio = 1.00 (M 共享)")
print(f"training FLOPs ratio = {N:.2f}x, activation memory ~ {N:.2f}x, "
      f"decoding cost = 1.00x")
print(f"supervision terms: TF = {L}  TeaForN = {N*L}  (x{N})")
print(f"fraction of terms involving self-generated tokens = {(N-1)/N:.4f}")

# ---------- 2. 第 i 项的梯度尺度 ~ rho^(i-1) ----------
d = 32
rng = np.random.default_rng(0)
Q, _ = np.linalg.qr(rng.normal(size=(d, d)))


def make_M(rho):
    return Q @ np.diag(np.linspace(0.4, 1.0, d) * rho) @ Q.T


def grad_norm(rho, steps=8):
    M = make_M(rho)
    b = rng.normal(size=d)
    h = rng.normal(size=d)
    y = rng.normal(size=d)
    hs = [h.copy()]
    for _ in range(steps):
        h = M @ h + b
        hs.append(h.copy())
    norms = []
    for i in range(1, steps + 1):
        delta = hs[i] - y
        g = np.zeros((d, d))
        # 沿 k = i..1 反传
        k = i
        dk = delta
        while k >= 1:
            g += np.outer(dk, hs[k - 1])
            dk = M.T @ dk
            k -= 1
        norms.append(np.linalg.norm(g))
    return norms


for rho in [0.9, 1.0, 1.1]:
    nr = grad_norm(rho)
    print(f"rho={rho:.1f}: grad norms = " + " ".join(f"{v:.3e}" for v in nr))

# ---------- 3. 训练/解码前缀误差概率的错配 ----------
t = np.arange(1, L + 1)
err_dec = 1 - (1 - eps) ** (t - 1)                  # 解码到第 t 步时前缀出错的概率
err_tf = np.zeros_like(t, dtype=float)               # teacher forcing：前缀永远正确
mis_tf = np.abs(err_dec - err_tf)
best = np.inf
for i in range(1, N + 1):
    err_i = 1 - (1 - eps) ** (i - 1)
    mis = np.abs(err_dec - err_i)
    best = min(best, mis.mean())
    print(f"iteration i={i}: prefix error={err_i:.4f}  mean mismatch={mis.mean():.4f}")
print(f"mean mismatch TF = {mis_tf.mean():.4f}, best single iteration = {best:.4f}")

# TeaForN：把 {0..N-1} 个自喂步都当监督目标，误差是到最近一档的距离
steps = np.array([1 - (1 - eps) ** k for k in range(N)])
mis_tea = np.array([np.min(np.abs(steps - e)) for e in err_dec])
print(f"mean mismatch TeaForN(N={N}) = {mis_tea.mean():.4f}")

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
ax.bar(["params", "train FLOPs", "memory", "decode"],
       [1.0, N, N, 1.0], color=["tab:gray", "tab:red", "tab:orange", "tab:blue"])
ax.set_ylabel("relative cost vs plain TF")
ax.set_title("shared M: only compute is multiplied")
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
for rho in [0.9, 1.0, 1.1]:
    nr = np.array(grad_norm(rho))
    ax.semilogy(np.arange(1, len(nr) + 1), nr / nr[0], "o-", label=f"rho={rho}")
ax.set_xlabel("iteration i")
ax.set_ylabel(r"$\|\partial L_i/\partial M\|$ (normalized)")
ax.set_title("deeper look-ahead: gradient grows with $i$")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[2]
ax.plot(t, err_dec, "k-", label="decoding prefix error")
ax.plot(t, err_tf, "b--", label="TF training (i=1)")
ax.plot(t, mis_tea, "r-", label=f"TeaForN mismatch (N={N})")
ax.set_xlabel("position t")
ax.set_ylabel("probability")
ax.set_title("training matches decoding prefix error")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_18_teaforn_lookahead.png", dpi=150, bbox_inches="tight")
print("saved fig_07_18_teaforn_lookahead.png")
