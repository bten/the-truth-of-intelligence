# -*- coding: utf-8 -*-
"""
相对位置编码的探针缺陷：把相对位置加到 Attention 矩阵上的模型，无法完成
"输入全 0、输出 1..n" 的探针任务。

  - 输入全 0（同一 token）时，所有 v_j 相同，softmax 行和为 1，于是
        o_i = sum_j a_ij v_j = (sum_j a_ij) v = v
    每个位置输出完全相同，模型不可能输出各不相同的 1..n；
  - 绝对位置直接加在输入上，q/k/v 随位置变化，探针可解；
  - 三种对策：(1) 去掉 softmax 的分母（因果 + l2 归一化）；(2) 补 [CLS]/[SEP] 标记；
    (3) 把位置相关项直接加到 Q/K（等价于让 v 随位置变化）。

参考：苏剑林《相对位置编码Transformer的一个理论缺陷与对策》
      https://spaces.ac.cn/archives/9105

运行：python ch08_relative_pos_probe.py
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
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)

n, d = 16, 32


def sinusoidal(pos, dim):
    """标准 Sinusoidal 绝对位置编码。"""
    i = np.arange(dim // 2)
    theta = 10000.0 ** (-2.0 * i / dim)
    ang = pos[:, None] * theta[None, :]
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=1)


def ridge_readout(O, target):
    """最小二乘线性读出：把输出向量映射到位置编号，返回 (RMSE, R^2, 预测值)。"""
    A = np.concatenate([O, np.ones((O.shape[0], 1))], axis=1)
    w, *_ = np.linalg.lstsq(A, target, rcond=None)
    pred = A @ w
    rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
    r2 = float(1.0 - np.sum((pred - target) ** 2) / np.sum((target - target.mean()) ** 2))
    return rmse, r2, pred


# ---------- 固定权重（温和缩放，避免 softmax 饱和） ----------
W_Q = rng.normal(scale=0.1, size=(d, d))
W_K = rng.normal(scale=0.1, size=(d, d))
W_V = rng.normal(scale=0.1, size=(d, d))

e0 = rng.normal(size=d)                      # 全 0 输入对应的同一个 token 向量
mark_a = rng.normal(size=d) * 1.5            # 前置标记（类似 [CLS]）
mark_b = rng.normal(size=d) * 1.5            # 后置标记（类似 [SEP]）

pos = np.arange(n)
REL_BIAS = -0.1 * np.abs(pos[:, None] - pos[None, :])   # g(i-j)，加在 softmax 之前


def attention(X, bias=None, norm="softmax", causal=False):
    """单头 self-attention：o_i = sum_j a_ij v_j。"""
    Q, K, V = X @ W_Q, X @ W_K, X @ W_V
    S = Q @ K.T / np.sqrt(d)
    if bias is not None:
        S = S + bias
    if causal:
        mask = np.tril(np.ones(S.shape, dtype=bool))
        S = np.where(mask, S, -1e9)
    if norm == "softmax":                    # a_ij = e^{b_ij} / sum_j e^{b_ij}
        S = S - S.max(axis=1, keepdims=True)
        E = np.exp(S)
        A = E / E.sum(axis=1, keepdims=True)
    else:                                    # l2 归一化：分母换成 sqrt(sum e^{2b})
        E = np.exp(S - S.max(axis=1, keepdims=True))
        A = E / np.sqrt((E ** 2).sum(axis=1, keepdims=True))
    return A @ V, A


target = pos + 1.0                           # 期望输出 1..n
std = float(target.std())

# ---------- 四种情形 ----------
X_zero = np.tile(e0, (n, 1))                                  # 输入全 0
O_rel, A_rel = attention(X_zero, bias=REL_BIAS, norm="softmax")
O_abs, A_abs = attention(X_zero + sinusoidal(pos, d), bias=None, norm="softmax")
O_l2, A_l2 = attention(X_zero, bias=REL_BIAS, norm="l2", causal=True)

# 补标记：[CLS] 0 ... 0 [SEP]，只取中间 n 个位置的输出
X_mark = np.vstack([mark_a[None, :], X_zero, mark_b[None, :]])
pl = np.arange(n + 2)
bias_mark = -0.1 * np.abs(pl[:, None] - pl[None, :])
O_mark_all, _ = attention(X_mark, bias=bias_mark, norm="softmax")
O_mark = O_mark_all[1:-1]

cases = [("相对位置", O_rel), ("绝对位置", O_abs),
         ("相对+l2(因果)", O_l2), ("相对+标记token", O_mark)]
res = {name: ridge_readout(O, target) for name, O in cases}

print("=== 探针：输入全 0，期望输出 1..n ===")
print(f"相对位置编码：输出两两最大距离 = "
      f"{np.max(np.linalg.norm(O_rel[:, None] - O_rel[None], axis=-1)):.2e}，"
      f"本质不同的输出个数 = {len(np.unique(np.round(O_rel, 10), axis=0))}")
for name, (rmse, r2, _) in res.items():
    print(f"{name:14s} RMSE = {rmse:.3f}，R^2 = {r2:+.3f}"
          f"（位置标准差 {std:.3f}）")
print(f"softmax 行和 = {A_rel.sum(1)[0]:.6f}；l2 行和范围 = "
      f"[{A_l2.sum(1).min():.2f}, {A_l2.sum(1).max():.2f}]")
print(f"标记 token 情形：输出两两最大距离 = "
      f"{np.max(np.linalg.norm(O_mark[:, None] - O_mark[None], axis=-1)):.4f}")

# ---------- 作图 ----------
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

ax = axes[0, 0]


def pca2(O):
    """按各自均值中心化后取前两个主成分。"""
    Zc = O - O.mean(axis=0)
    _, _, Vt = np.linalg.svd(Zc, full_matrices=False)
    return Zc @ Vt[:2].T


ax.plot(*pca2(O_rel).T, "o", ms=10, label="相对位置（16 点重合于原点）")
ax.plot(*pca2(O_abs).T, "s-", ms=4, lw=1, label="绝对位置")
ax.set_xlabel("第 1 主成分（已中心化）")
ax.set_ylabel("第 2 主成分（已中心化）")
ax.set_title("(a) 相对位置的输出扰动恒为 0")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

ax = axes[0, 1]
for name in ["相对位置", "绝对位置"]:
    _, _, pred = res[name]
    ax.plot(pos + 1, pred, "o-", label=f"{name}（RMSE={res[name][0]:.2f}）")
ax.plot(pos + 1, target, "k--", lw=1, label="理想")
ax.set_xlabel("真实位置 i")
ax.set_ylabel("线性读出的位置")
ax.set_title("(b) 探针：相对位置读出失败，绝对位置成功")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

ax = axes[1, 0]
for name in ["相对+l2(因果)", "相对+标记token"]:
    _, _, pred = res[name]
    ax.plot(pos + 1, pred, "o-", label=f"{name}（RMSE={res[name][0]:.2f}）")
ax.plot(pos + 1, target, "k--", lw=1, label="理想")
ax.set_xlabel("真实位置 i")
ax.set_ylabel("线性读出的位置")
ax.set_title("(c) 打破行和为 1 之后，探针重新可解")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

ax = axes[1, 1]
ax.bar([0, 1], [A_rel.sum(1).mean(), A_l2.sum(1).mean()],
       color=["tab:blue", "tab:orange"], alpha=0.8, width=0.5)
ax.axhline(1.0, color="k", ls="--", lw=1, label="行和 = 1")
for k, v in enumerate([A_rel.sum(1).mean(), A_l2.sum(1).mean()]):
    ax.text(k, v + 0.3, f"{v:.2f}", ha="center")
ax.set_xticks([0, 1])
ax.set_xticklabels(["softmax\n(行和=1)", "因果+l2\n(行和≠1)"])
ax.set_ylabel("Attention 矩阵行和")
ax.set_title("(d) 缺陷的根源：行和为 1 使输出被“平均”成常数")
ax.legend(fontsize=9)
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_07_08_relative_pos_probe.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_08_relative_pos_probe.png")
