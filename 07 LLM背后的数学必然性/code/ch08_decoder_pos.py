"""
Decoder-only 的 LLM 为什么需要位置编码？
参考：苏剑林《Decoder-only的LLM为什么需要位置编码？》
      https://spaces.ac.cn/archives/10347

  1) Causal Attention 本身不是置换等变的，NoPE 因此可以"非平凡地"工作；
  2) NoPE 把位置藏进输出的方差：均匀权重时
         y_n = (1/n) sum_{m<=n} v_m,  E||y_n||^2/d = sigma^2/n,
     位置 n 只能通过单个标量 sigma^2/n 被识别；
  3) 这个标量分辨率随 n 衰减，p(n)=1/sqrt(n) 时相邻位置差 ~ 1/(2n)，
     在 float32 精度下 n ~ 4.2e6 之后彻底无法区分。

运行：python ch08_decoder_pos.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
d = 64
L = 4096
sigma = 1.0

# ---------- 1. NoPE 的方差辨位 ----------
V = rng.standard_normal((L, d)) * sigma
Y = np.cumsum(V, axis=0) / np.arange(1, L + 1)[:, None]
ms = (Y ** 2).mean(axis=1)                 # 每个位置的 MS = ||y_n||^2 / d
ns = np.arange(1, L + 1)
theory = sigma ** 2 / ns

sel = ns >= 8
rel_err = np.abs(ms[sel] * ns[sel] - 1.0)
print("=== NoPE：位置藏在输出方差里 ===")
for n in (8, 64, 512, 4096):
    print(f"n={n:>5}: 实测 MS={ms[n-1]:.6f}, 理论 sigma^2/n={1.0/n:.6f}")
print(f"n>=8 时 |MS*n - 1| 的平均值 = {rel_err.mean():.4f}")
print(f"MS 与 1/n 的 Pearson 相关 = {np.corrcoef(ms, theory)[0, 1]:.6f}")

# ---------- 2. 相邻位置的分辨率 ----------
def rel_res(n):
    # (1/sqrt(n) - 1/sqrt(n+1)) / (1/sqrt(n))
    return 1.0 - np.sqrt(n / (n + 1.0))

eps32 = np.finfo(np.float32).eps
print("\n=== 单个标量 p(n)=1/sqrt(n) 的位置分辨率 ===")
for n in (512, 4096, 65536):
    print(f"n={n:>6}: 相邻位置相对差 = {rel_res(n):.3e}")
n_limit = 1.0 / (2.0 * eps32)
print(f"float32 eps={eps32:.3e}，可分辨上限 n ≈ 1/(2*eps) = {n_limit:.3e}")

# ---------- 3. 置换等变性：双向 vs 因果 ----------
T = 24
X = rng.standard_normal((T, d))
Wq = rng.standard_normal((d, d)) / np.sqrt(d)
Wk = rng.standard_normal((d, d)) / np.sqrt(d)
Wv = rng.standard_normal((d, d)) / np.sqrt(d)


def attention(Xin, causal):
    Q, K, Vv = Xin @ Wq, Xin @ Wk, Xin @ Wv
    S = Q @ K.T / np.sqrt(d)
    if causal:
        S = np.where(np.tril(np.ones((T, T), dtype=bool)), S, -np.inf)
    S = S - S.max(axis=1, keepdims=True)
    A = np.exp(S)
    A /= A.sum(axis=1, keepdims=True)
    return A @ Vv


perm = rng.permutation(T)


def relnorm(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


err_bi = relnorm(attention(X[perm], False), attention(X, False)[perm])
err_ca = relnorm(attention(X[perm], True), attention(X, True)[perm])
print("\n=== 置换等变性（Y' 与 P_sigma Y 的相对误差）===")
print(f"双向 Attention : {err_bi:.3e}  （应当为 0）")
print(f"Causal Attention: {err_ca:.3e}  （显著非零）")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ax.loglog(ns, ms, lw=1.2, label="empirical MS of NoPE output")
ax.loglog(ns, theory, "--", lw=1.2, label="theory: sigma^2 / n")
ax.set_xlabel("position n")
ax.set_ylabel("mean square  ||y_n||^2 / d")
ax.set_title("NoPE hides position in the output variance")
ax.legend()
ax.grid(alpha=0.3, which="both")

ax = axes[1]
nn = np.logspace(0, 8, 400)
ax.loglog(nn, [rel_res(n) for n in nn], lw=1.5,
          label="relative gap between p(n) and p(n+1)")
ax.axhline(eps32, color="tab:red", ls="--", label="float32 eps")
ax.set_xlabel("position n")
ax.set_ylabel("relative resolution")
ax.set_title("A single scalar loses resolution as n grows")
ax.legend()
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_07_04_decoder_pos.png", dpi=150)
print("\n图已保存：fig_07_04_decoder_pos.png")
