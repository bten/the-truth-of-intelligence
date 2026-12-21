# -*- coding: utf-8 -*-
"""
无损放大一个 Transformer：把宽度乘以 k，函数输出完全不变

参考：苏剑林《我们可以无损放大一个Transformer模型吗（一）》
      https://spaces.ac.cn/archives/8444

核心构造：把每个标量坐标 x_i 换成 k 份 x_i/sqrt(k)，记作 T_k(x)。
对线性层 y = xW + b（输入已是 T_k 形式），若令
      W̃[ka+r, kb+s] = alpha * W[a, b],   b̃[kb+s] = beta * b[b],
则输出每个坐标等于 alpha*sqrt(k) * y_b + beta*b_b，于是：
      输出要"重复 k 份"   -> alpha = 1/sqrt(k), beta = 1
      输出要"再除 sqrt(k)" -> alpha = 1/k,       beta = 1/sqrt(k)
逐层套用即可让整个网络成为恒等扩宽，输出 logits 逐位相同（误差 ~1e-15）。

唯一例外是带尺度缩放的 Attention 与 RoPE：
  * Attention 除以 sqrt(k d') 会多出一个 sqrt(k)，需把 q、k 各乘 k^{1/4}；
  * RoPE 必须让成对的坐标共享同一个旋转角，否则无法无损。

运行：python ch20_lossless_widen.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams["axes.unicode_minus"] = False
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(2)
out_dir = os.path.dirname(os.path.abspath(__file__))


def rep_k(x, k):
    """T_k：每个坐标重复 k 次，再除以 sqrt(k)"""
    return np.repeat(x, k, axis=-1) / np.sqrt(k)


def ln(x, gamma, beta, eps=0.0):
    # eps 必须取 0：LN 的 eps 加在方差上，放大后会变成 k*eps，
    # 恒等关系会被破坏（差异约 (k-1)eps/(2 sigma^2)）。
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * gamma + beta, (x - mu), var


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


class MiniBERT:
    """一层 attention + 一层 FFN 的玩具 BERT，用于验证扩宽是否无损"""

    def __init__(self, d=8, n_head=2, k=1):
        self.d, self.n_head, self.k = d, n_head, k
        dd = d * k
        self.E = rng.normal(size=(32, dd)) * 0.3
        self.g1 = 1 + 0.1 * rng.normal(size=dd)
        self.b1 = 0.1 * rng.normal(size=dd)
        self.Wq = rng.normal(size=(dd, dd)) / np.sqrt(dd)
        self.bq = 0.1 * rng.normal(size=dd)
        self.Wk = rng.normal(size=(dd, dd)) / np.sqrt(dd)
        self.bk = 0.1 * rng.normal(size=dd)
        self.Wv = rng.normal(size=(dd, dd)) / np.sqrt(dd)
        self.bv = 0.1 * rng.normal(size=dd)
        self.Wo = rng.normal(size=(dd, dd)) / np.sqrt(dd)
        self.bo = 0.1 * rng.normal(size=dd)
        self.W1 = rng.normal(size=(dd, 2 * dd)) / np.sqrt(dd)
        self.b_1 = 0.1 * rng.normal(size=2 * dd)
        self.W2 = rng.normal(size=(2 * dd, dd)) / np.sqrt(2 * dd)
        self.b_2 = 0.1 * rng.normal(size=dd)
        self.g2 = 1 + 0.1 * rng.normal(size=dd)
        self.b2 = 0.1 * rng.normal(size=dd)

    def forward(self, ids, scale=True, act="gelu"):
        d, k = self.d, self.k
        dd = d * k
        h = self.E[ids]                                   # 已是 T 形式
        h = ln(h, self.g1, self.b1)[0]
        q = h @ self.Wq + self.bq
        kk = h @ self.Wk + self.bk
        v = h @ self.Wv + self.bv
        # 拆成多头
        def heads(x):
            return x.reshape(*x.shape[:-1], self.n_head, dd // self.n_head).transpose(0, 2, 1, 3)
        qh, kh, vh = heads(q), heads(kk), heads(v)
        denom = np.sqrt(dd // self.n_head) if scale else 1.0
        A = softmax(qh @ kh.transpose(0, 1, 3, 2) / denom)
        o = (A @ vh).transpose(0, 2, 1, 3).reshape(*h.shape)
        h = h + (o @ self.Wo + self.bo)
        h = ln(h, self.g2, self.b2)[0]
        z = h @ self.W1 + self.b_1
        z = gelu(z) if act == "gelu" else np.maximum(z, 0.0)
        h = h + (z @ self.W2 + self.b_2)
        h = ln(h, self.g2, self.b2)[0]
        logits = h @ self.E.T
        return logits, A


def widened_model(k, scale=True):
    """用 k=1 的模型构造 k 倍宽的等价模型"""
    base = MiniBERT(d=8, n_head=2, k=1)
    m = MiniBERT(d=8, n_head=2, k=k)
    d, dd = 8, 8 * k
    m.E = rep_k(base.E, k)
    m.g1 = rep_k(base.g1, k)
    m.b1 = rep_k(base.b1, k)
    m.g2 = rep_k(base.g2, k)
    m.b2 = rep_k(base.b2, k)

    def attn_w(W, b, qk=False):
        # 输入 T，输出 T：alpha=1/k, beta=1/sqrt(k)
        Wn = np.repeat(np.repeat(W, k, axis=0), k, axis=1) / k
        bn = np.repeat(b, k) / np.sqrt(k)
        if qk and scale:                      # 多出来的 sqrt(k) 由 q、k 各补 k^{1/4}
            Wn = Wn * k ** 0.25
            bn = bn * k ** 0.25
        return Wn, bn

    m.Wq, m.bq = attn_w(base.Wq, base.bq, qk=True)
    m.Wk, m.bk = attn_w(base.Wk, base.bk, qk=True)
    m.Wv, m.bv = attn_w(base.Wv, base.bv)
    # 输出投影：输入 T，输出 T
    m.Wo = np.repeat(np.repeat(base.Wo, k, axis=0), k, axis=1) / k
    m.bo = np.repeat(base.bo, k) / np.sqrt(k)
    # FFN：第一层 输入 T -> 输出 repeat（alpha=1/sqrt(k), beta=1）
    m.W1 = np.repeat(np.repeat(base.W1, k, axis=0), k, axis=1) / np.sqrt(k)
    m.b_1 = np.repeat(base.b_1, k)
    # 第二层 输入 repeat -> 输出 T（alpha=1/(k sqrt(k)), beta=1/sqrt(k)）
    m.W2 = np.repeat(np.repeat(base.W2, k, axis=0), k, axis=1) / (k * np.sqrt(k))
    m.b_2 = np.repeat(base.b_2, k) / np.sqrt(k)
    return base, m


ids = rng.integers(0, 32, size=(4, 12))
print("=== 恒等扩宽：k 倍宽模型与原模型的 logits 差异（BERT 式 sqrt(d) 缩放 + GELU）===")
res = {}
for k in (2, 3, 4):
    base, wide = widened_model(k, scale=True)
    lb, _ = base.forward(ids)
    lw, _ = wide.forward(ids)
    diff = np.abs(lw - lb).max()
    res[k] = diff
    print("k=%d: max|logits_wide - logits_base| = %.3e，相对误差 = %.3e"
          % (k, diff, diff / np.abs(lb).max()))

# T5 风格：无 attention 缩放 + ReLU，此时统一用 alpha=1/k 即可
base = MiniBERT(d=8, n_head=2, k=1)
wide = MiniBERT(d=8, n_head=2, k=2)
wide.E = rep_k(base.E, 2)
for name, W in (("Wq", base.Wq), ("Wk", base.Wk), ("Wv", base.Wv), ("Wo", base.Wo)):
    setattr(wide, name, np.repeat(np.repeat(W, 2, 0), 2, 1) / 2)
for name, b in (("bq", base.bq), ("bk", base.bk), ("bv", base.bv), ("bo", base.bo)):
    setattr(wide, name, np.repeat(b, 2) / np.sqrt(2))
for name in ("g1", "b1", "g2", "b2"):
    setattr(wide, name, rep_k(getattr(base, name), 2))
wide.W1 = np.repeat(np.repeat(base.W1, 2, 0), 2, 1) / 2
wide.b_1 = np.repeat(base.b_1, 2) / np.sqrt(2)
wide.W2 = np.repeat(np.repeat(base.W2, 2, 0), 2, 1) / 2
wide.b_2 = np.repeat(base.b_2, 2) / np.sqrt(2)
lb, _ = base.forward(ids, scale=False, act="relu")
lw, _ = wide.forward(ids, scale=False, act="relu")
print("\n无缩放 Attention + ReLU：k=2 时 max|Δlogits| = %.3e" % np.abs(lw - lb).max())

# ----------------------------------------------------------------------
# RoPE：成对重复 + 共享旋转角才能无损
# ----------------------------------------------------------------------
def rope(x, pos, angles):
    """x: (batch, seq, d')；angles: 长度 d'/2 的旋转频率"""
    x = x.copy()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    th = pos[None, :, None] * angles[None, None, :]
    c, s = np.cos(th), np.sin(th)
    x[..., 0::2] = x1 * c - x2 * s
    x[..., 1::2] = x1 * s + x2 * c
    return x


d_prime = 16
seq = 24
base_angles = 10000.0 ** (-2.0 * np.arange(d_prime // 2) / d_prime)
q = rng.normal(size=(2, seq, d_prime))
kk = rng.normal(size=(2, seq, d_prime))
pos = np.arange(seq)
score_ref = q @ kk.transpose(0, 2, 1)                # 未加 RoPE 的参考
q_r = rope(q, pos, base_angles)
k_r = rope(kk, pos, base_angles)
score_ref_r = q_r @ k_r.transpose(0, 2, 1)

# (a) 坐标级重复（把每维重复两次）
q_naive = rep_k(q, 2)
k_naive = rep_k(kk, 2)
angles_naive = 10000.0 ** (-2.0 * np.arange(d_prime) / (2 * d_prime))
s_naive = rope(q_naive, pos, angles_naive) @ rope(k_naive, pos, angles_naive).transpose(0, 2, 1)

# (b) 成对重复，但沿用普通的角频率表
def rep_pairs(x, k):
    b, s, d = x.shape
    y = np.repeat(x.reshape(b, s, d // 2, 2), k, axis=2)
    return y.reshape(b, s, d * k) / np.sqrt(k)

q_pair = rep_pairs(q, 2)
k_pair = rep_pairs(kk, 2)
angles_pair = 10000.0 ** (-2.0 * np.arange(d_prime) / (2 * d_prime))   # 16 个角，仍不共享
s_pair = rope(q_pair, pos, angles_pair) @ rope(k_pair, pos, angles_pair).transpose(0, 2, 1)

# (c) 成对重复 + 每个旋转角重复两次（共享角）
angles_shared = np.repeat(base_angles, 2)
s_shared = rope(q_pair, pos, angles_shared) @ rope(k_pair, pos, angles_shared).transpose(0, 2, 1)

ref = score_ref_r
rel = lambda s: np.abs(s - ref).max() / np.abs(ref).max()
print("\n=== RoPE 下的扩宽误差（相对值）===")
print("坐标级重复（错误分组）        : %.3e" % rel(s_naive))
print("成对重复（沿用旧角频率表）    : %.3e" % rel(s_pair))
print("成对重复 + 复制角频率（共享角）: %.3e" % rel(s_shared))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
ks = list(res.keys())
axes[0].bar([str(k) for k in ks], [res[k] for k in ks], color="#2b6cb0")
for i, k in enumerate(ks):
    axes[0].text(i, res[k], "%.1e" % res[k], ha="center", va="bottom", fontsize=9)
axes[0].set_xlabel("放大倍数 k")
axes[0].set_ylabel("max |Δlogits|")
axes[0].set_title("恒等扩宽：输出逐位相同（机器精度）")
axes[0].set_ylim(0, max(res.values()) * 1.5)

names = ["坐标级重复", "成对重复", "成对+共享角"]
vals = [rel(s_naive), rel(s_pair), rel(s_shared)]
axes[1].bar(names, vals, color=["#c53030", "#dd6b20", "#2f855a"])
axes[1].set_yscale("log")
axes[1].set_ylabel("RoPE 注意力分数相对误差")
axes[1].set_title("RoPE 下：只有共享旋转角才能无损")
for i, v in enumerate(vals):
    axes[1].text(i, v, "%.1e" % v, ha="center", va="bottom", fontsize=9)
axes[1].grid(alpha=0.3, axis="y")

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_20_lossless_widen.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_20_lossless_widen.png")
