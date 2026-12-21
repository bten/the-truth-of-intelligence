# -*- coding: utf-8 -*-
"""
从 Performer 到线性 Attention：随机矩阵 + exp 激活，以及秩的天花板
参考：苏剑林《Transformer升级之路：3、从Performer到Linear Attention》
      https://spaces.ac.cn/archives/8338

Performer 的特征是 phi(x) = exp(Wᵀx - |x|^2/2)/sqrt(m)。其中只依赖 q 的常数
在注意力归一化中会被完全约掉，于是"剩下的就是一个 exp 激活 + 一个可训练的投影"。
但换成线性 Attention 后，注意力矩阵的秩被特征维度 m 卡死，这是它掉点的根源。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['mathtext.fontset'] = 'cm'
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)
n, d = 64, 16
Q = rng.standard_normal((n, d))
K = rng.standard_normal((n, d))
V = rng.standard_normal((n, d))


def softmax_rows(A):
    A = A - A.max(1, keepdims=True)
    E = np.exp(A)
    return E / E.sum(1, keepdims=True)


S = (Q @ K.T) / np.sqrt(d)
P = softmax_rows(S)
O_ref = P @ V


def elu(x):
    return np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1)


def linear_attention(fq, fk):
    C = fk.T @ V
    z = fk.sum(0)
    return (fq @ C) / (fq @ z)[:, None]


# ---------- 1. 只依赖 query 的常数会被约掉 ----------
m = 4 * d
W = rng.standard_normal((d, m)) / np.sqrt(d)
q_feat_plain = np.exp(Q @ W)                                  # 去掉 -|q|^2/2 与 1/sqrt(m)
q_feat_perf = np.exp(Q @ W - 0.5 * (Q ** 2).sum(1, keepdims=True)) / np.sqrt(m)
k_feat = np.exp(K @ W - 0.5 * (K ** 2).sum(1, keepdims=True)) / np.sqrt(m)

o_plain = linear_attention(q_feat_plain, k_feat)
o_perf = linear_attention(q_feat_perf, k_feat)
print("=== 只依赖 query 的常数在归一化中消去 ===")
print("  去掉 -|q|^2/2 与 1/sqrt(m) 后，输出相对差 %.2e" %
      (np.linalg.norm(o_plain - o_perf) / np.linalg.norm(o_perf)))

# ---------- 2. 秩的天花板 ----------
def rank(A, tol=1e-8):
    s = np.linalg.svd(A, compute_uv=False)
    return int((s > tol * s[0]).sum())


A_std = np.exp(S)
W16 = rng.standard_normal((d, d)) / np.sqrt(d)
A_lin_d = np.exp(Q @ W16) @ np.exp(K @ W16).T
A_lin_64 = np.exp(Q @ W) @ np.exp(K @ W).T

print("\n=== 注意力 score 矩阵的秩（n=64）===")
print("  标准 exp(QK^T)：%d；线性 m=d=16：%d；线性 m=4d=64：%d"
      % (rank(A_std), rank(A_lin_d), rank(A_lin_64)))
print("  线性 Attention 的秩不超过 m，这正是它表达力不足的根源")

# ---------- 3. 1+elu 是 exp 的一阶近似 ----------
xs = np.linspace(-0.5, 0.5, 9)
dev = np.abs(1 + elu(xs) - np.exp(xs)).max()
print("\n=== 1+elu(x) 与 exp(x) ===")
print("  |x|<=0.5 时最大偏差 %.3f；x>0 时 1+elu(x) 精确等于 1+x（exp 的一阶泰勒）" % dev)

# ---------- 4. 不同激活核的输出误差（随机投影平均） ----------
def build(name, Wm):
    qh, kh = Q @ Wm, K @ Wm
    if name == "1+elu":
        return 1 + elu(qh), 1 + elu(kh)
    if name == "relu^2":
        return np.maximum(qh, 0) ** 2, np.maximum(kh, 0) ** 2
    if name == "exp":
        return np.exp(qh), np.exp(kh)
    return (np.exp(qh - 0.5 * (Q ** 2).sum(1, keepdims=True)) / np.sqrt(m),
            np.exp(kh - 0.5 * (K ** 2).sum(1, keepdims=True)) / np.sqrt(m))


names = ["1+elu", "relu^2", "exp", "Performer"]
errs = {k: [] for k in names}
for t in range(60):
    r = np.random.default_rng(100 + t)
    Wm = r.standard_normal((d, m)) / np.sqrt(d)
    for name in names:
        fq, fk = build(name, Wm)
        errs[name].append(np.linalg.norm(linear_attention(fq, fk) - O_ref) / np.linalg.norm(O_ref))

print("\n=== 各激活核的输出相对误差（m=4d=64，60 次随机投影）===")
for name in names:
    print("  %-10s 平均 %.3f，标准差 %.3f" % (name, np.mean(errs[name]), np.std(errs[name])))
print("  几种核差别不大——决定线性 Attention 效果的是特征维度 m，而不是激活函数")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

axes[0].bar(["标准\nsoftmax", "线性\nm=d", "线性\nm=4d"],
            [rank(A_std), rank(A_lin_d), rank(A_lin_64)],
            color=["#444", "#c66", "#66c"])
axes[0].axhline(n, color="gray", ls=":", label="n = 64")
axes[0].set_ylabel("注意力矩阵的秩")
axes[0].set_title("线性 Attention 的秩被特征维度卡住")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3, axis="y")

means = [np.mean(errs[k]) for k in names]
stds = [np.std(errs[k]) for k in names]
axes[1].bar(names, means, yerr=stds, capsize=4, color=["#888", "#999", "#e55", "#55e"])
axes[1].set_ylabel("输出相对误差")
axes[1].set_title("m=4d 的随机特征下，各激活核误差同量级")
axes[1].tick_params(axis="x", rotation=12)
axes[1].grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_07_05_performer_linear_form.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_05_performer_linear_form.png")
