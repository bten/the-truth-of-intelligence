"""
RoPE 的底数选择原则：语义聚合给出的下界
参考：苏剑林《Transformer升级之路：18、RoPE的底数选择原则》
      https://spaces.ac.cn/archives/10122

  语义聚合要求（m = n - m 为相对距离）
      E[q^T R_m (q+eps)] >= E[q^T R_m k]
  对独立同分布 q,k 展开，等价于
      f_b(m) = sum_{i=0}^{d/2-1} cos(m * b^{-2i/d}) >= 0,
      m = 0,1,...,L-1.
  因此 b 存在一个下界 b*(L) = inf{b : f_b(m) >= 0, m < L}。

运行：python ch08_rope_base.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
d = 128
idx = np.arange(d // 2)


def f_base(b, m):
    theta = b ** (-2.0 * idx / d)
    return np.cos(np.outer(np.atleast_1d(m), theta)).sum(axis=1)


def min_f(b, L):
    return f_base(b, np.arange(L)).min()


def b_star(L, n_coarse=350, n_fine=200):
    """在 [0.5L, 200L] 上对数扫描，再在首个可行点前细化。"""
    bs = np.geomspace(0.5 * L, 200.0 * L, n_coarse)
    lo = bs[0]
    hi = None
    for b in bs:
        if min_f(b, L) >= 0:
            hi = b
            break
        lo = b
    if hi is None:
        return np.nan
    fine = np.linspace(lo, hi, n_fine)
    for b in fine:
        if min_f(b, L) >= 0:
            return b
    return hi


# ---------- 1. 固定 b=10000 时能维持非负的最大长度 ----------
mm = np.arange(0, 200001)
vals = f_base(10000.0, mm)
neg = np.where(vals < 0)[0]
first_neg = int(neg[0])
print("=== b=10000, d=128 ===")
print(f"f_b(m) 首个负值出现在 m = {first_neg}")
print(f"即 b=10000 只保证 m < {first_neg} 时语义聚合不等式成立")

# ---------- 2. 数值求解 b*(L) ----------
print("\n=== 数值下界 b*(L) ===")
Ls = [512, 1024, 2048, 4096, 8192]
ref = {1024: 4.3e3, 2048: 1.2e4, 4096: 2.7e4, 8192: 8.4e4}
bs = []
for L in Ls:
    b = b_star(L)
    bs.append(b)
    tag = f", 原文 {ref[L]:.1e}" if L in ref else ""
    print(f"L={L:>5}: b* = {b:.3e}, b*/L = {b / L:.2f}{tag}")

print(f"\n渐近估计 b ≈ L/x0，x0=0.6165 ⇒ b/L >= {1/0.6165:.3f}")
print(f"全部数值解满足 b*/L > 1.62: {all(b / L > 1.62 for b, L in zip(bs, Ls))}")

# ---------- 3. 直接 Monte Carlo 验证语义聚合不等式 ----------
mu, sd, lag, b0 = 0.5, 0.3, 10, 10000.0
N = 200000
Q = rng.normal(mu, sd, (N, d))
K = rng.normal(mu, sd, (N, d))
Eps = rng.normal(0.0, sd, (N, d))
Kt = Q + Eps
theta = b0 ** (-2.0 * idx / d)


def rope_batch(X, pos):
    v = X.reshape(N, d // 2, 2)
    ang = pos * theta
    c, s = np.cos(ang), np.sin(ang)
    out = np.empty_like(v)
    out[:, :, 0] = v[:, :, 0] * c - v[:, :, 1] * s
    out[:, :, 1] = v[:, :, 0] * s + v[:, :, 1] * c
    return out.reshape(N, d)


score_sim = (Q * rope_batch(Kt, lag)).sum(axis=1)
score_rand = (Q * rope_batch(K, lag)).sum(axis=1)
mc = np.mean(score_sim - score_rand)
th = 2.0 * sd ** 2 * f_base(b0, lag)[0]
print(f"\n=== 语义聚合不等式（m={lag}, b={b0:.0f}）===")
print(f"Monte Carlo 期望差 = {mc:.4f}")
print(f"理论值 2*sigma^2*f_b(m) = {th:.4f}")
print(f"相对误差 = {abs(mc - th) / abs(th):.3e}")

# ---------- 4. 部分旋转：不等式恒成立 ----------
print("\n=== 部分旋转（只转前 d/4 个频率）===")
min_partial = np.inf
for b in np.geomspace(1e2, 1e6, 50):
    th = np.zeros(d // 2)
    th[:d // 4] = b ** (-4.0 * np.arange(d // 4) / d)
    v = np.cos(np.outer(np.arange(4096), th)).sum(axis=1)
    min_partial = min(min_partial, v.min())
print(f"在 b in [1e2,1e6], m<4096 上 min f_b(m) = {min_partial:.3f} (>=0)")
print("部分旋转把每个被旋转频率配对成 (1 + cos)，恒为非负项")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ms = np.arange(0, 8192)
for b in (1e4, 3e4, 1e5):
    ax.plot(ms, f_base(b, ms), lw=1.1, label=f"b={b:.0e}")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("relative distance m")
ax.set_ylabel("f_b(m)")
ax.set_title("Larger base keeps f_b(m) non-negative for longer")
ax.set_ylim(-8, 64)
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
LL = np.array(Ls, dtype=float)
ax.loglog(LL, bs, "o-", label="numerical b*(L)")
ax.loglog(LL, 2.0 * LL, "--", label="asymptotic b = 2L")
ax.set_xlabel("maximum training length L")
ax.set_ylabel("minimal base b*")
ax.set_title("Base lower bound grows with context length")
ax.legend()
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_07_04_rope_base.png", dpi=150)
print("\n图已保存：fig_07_04_rope_base.png")
