# -*- coding: utf-8 -*-
"""T-TA：一次预测所有 token 的 MLM，为什么必须"Q 只带位置、K/V 钉死在输入"。

标准 MLM 每次只 mask 15% 的 token，所以一个 T token 的样本一次前向只监督
0.15T 个位置；T-TA 想用一次前向同时算 p(x_i|x_{-i})，i=1..T。要做到这一点，
第 i 个输出必须与第 i 个输入 token 无关：

  - 若 Q 含 token（Q=E+P），Attention 输出行 i 通过 q_i 直接看到 x_i，泄漏；
  - 即使 Q=P、并 mask 掉对角 Attention，第二层把第一层的 h 当 K/V 时，
    h_j (j!=i) 已经看过 x_i，x_i 又绕回来，仍然泄漏；
  - 所以 K/V 必须在每一层都固定为原始输入 E+P。Q 只带位置、K/V 固定，
    输出 i 才是"位置 i + 除 i 外的全部输入"的函数。

本脚本用纯 Attention（无残差/FFN，便于隔离）逐层测量
    max |output_0(E_0+delta) - output_0(E_0)| / scale
并对比每次前向监督的 token 数。

运行：python ch05_tta_mlm.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(7661)

T, d, Lmax = 8, 6, 4
E = rng.normal(size=(T, d))
P = rng.normal(0, 0.5, size=(T, d))


def softmax(S):
    S = S - S.max(axis=1, keepdims=True)
    A = np.exp(S)
    return A / A.sum(axis=1, keepdims=True)


def attn(Q, K, V, diag_mask=True):
    S = Q @ K.T / np.sqrt(d)
    if diag_mask:
        S = S - 1e9 * np.eye(T)
    return softmax(S) @ V


def run_standard(L):
    h = E + P
    for _ in range(L):
        h = attn(h, h, h, True)
    return h


def run_tta(L):
    Q = P.copy()
    KV = E + P
    for _ in range(L):
        Q = attn(Q, KV, KV, True)
    return Q


def run_q_token(L):
    """Q 含 token，但 K/V 固定：第一层就泄漏。"""
    Q = E + P
    KV = E + P
    for _ in range(L):
        Q = attn(Q, KV, KV, True)
    return Q


def run_kv_evolving(L):
    """Q 只带位置，但 K/V 逐层演化：第二层开始泄漏。"""
    Q = P.copy()
    h = E + P
    for _ in range(L):
        Q = attn(Q, h, h, True)
        h = attn(h, h, h, True)
    return Q


def leak(runner, L, delta=1e-3):
    global E
    base = runner(L)[0].copy()
    Ep = E.copy()
    Ep[0] += delta * rng.normal(size=d)
    E_orig = E
    E = Ep
    pert = runner(L)[0]
    E = E_orig
    return np.abs(pert - base).max() / (np.abs(base).max() + 1e-12)


print("[设置] T=%d，d=%d，单头 Attention，无残差/LayerNorm" % (T, d))
print("[泄漏] 输出位置 0 对 x_0 扰动的相对敏感度：")
for name, fn in [("standard BERT", run_standard),
                 ("Q=E+P, KV fixed", run_q_token),
                 ("Q=P, KV evolving", run_kv_evolving),
                 ("T-TA (Q=P, KV fixed)", run_tta)]:
    vals = [leak(fn, L) for L in range(1, Lmax + 1)]
    print("  %-22s L=1..4: %.3e / %.3e / %.3e / %.3e"
          % (name, *vals))

# ---------------- 监督效率 ----------------
for Tseq in [16, 64, 128, 512]:
    n_bert = 0.15 * Tseq
    print("[监督] T=%3d：标准 MLM 每次前向 %.1f 个 token，T-TA %d 个，"
          "比值 %.3f；覆盖全部位置需 %.2f 与 1 次前向"
          % (Tseq, n_bert, Tseq, Tseq / n_bert, 1 / 0.15))

# ---------------- 注意力矩阵的对角线 ----------------
S = (E + P) @ (E + P).T / np.sqrt(d)
S = S - 1e9 * np.eye(T)
W = softmax(S)
print("[mask] 对角线最大权重=%.3e，行和最大偏差=%.3e"
      % (np.abs(np.diag(W)).max(), np.abs(W.sum(1) - 1).max()))

# ---------------- 作图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
Ls = np.arange(1, Lmax + 1)

ax = axes[0]
for name, fn, c in [("standard BERT", run_standard, "tab:red"),
                    ("Q=E+P, KV fixed", run_q_token, "tab:orange"),
                    ("Q=P, KV evolving", run_kv_evolving, "tab:purple"),
                    ("T-TA", run_tta, "tab:green")]:
    ax.semilogy(Ls, [max(leak(fn, L), 1e-18) for L in Ls], "o-", label=name, color=c)
ax.set_xlabel("layers $L$"); ax.set_ylabel("relative sensitivity to $x_0$")
ax.set_title("(a) leakage: only fixed K/V stays at zero")
ax.legend(fontsize=7); ax.grid(alpha=0.3, which="both")

ax = axes[1]
Ts = np.array([16, 64, 128, 512])
ax.plot(Ts, 0.15 * Ts, "o-", label="standard MLM (15%)")
ax.plot(Ts, Ts, "s-", label="T-TA (all tokens)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("sequence length $T$"); ax.set_ylabel("tokens supervised per pass")
ax.set_title("(b) one pass supervises all positions")
ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")

ax = axes[2]
im = ax.imshow(W, cmap="viridis")
ax.set_title("(c) diagonal-masked attention")
ax.set_xlabel("key position"); ax.set_ylabel("query position")
fig.colorbar(im, ax=ax, fraction=0.046)

plt.tight_layout()
plt.savefig("fig_07_05_tta_mlm.png", dpi=150, bbox_inches="tight")
plt.close()
print("图片已保存: fig_07_05_tta_mlm.png")
