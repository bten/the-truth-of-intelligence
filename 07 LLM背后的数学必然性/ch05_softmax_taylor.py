# -*- coding: utf-8 -*-
"""
第5.10节验证代码：LogSumExp 与 Softmax 的泰勒展开

验证：
1. logsumexp 的级数展开（一阶/二阶/三阶）及其误差随 logit 尺度的变化；
2. softmax 的级数展开，截断后仍保持分量为 1 之和，但可能为负；
3. 一阶近似（VaLA）与二阶近似（线性注意力）对精确 softmax attention 的逼近误差。
"""

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
rng = np.random.default_rng(7)


def logsumexp(x):
    m = np.max(x)
    return m + np.log(np.sum(np.exp(x - m)))


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


def logsumexp_expand(x, order):
    n = len(x)
    y = x - x.mean()
    m2 = np.mean(y ** 2)
    m3 = np.mean(y ** 3)
    out = np.log(n) + x.mean()
    if order >= 2:
        out += m2 / 2.0
    if order >= 3:
        out += m3 / 6.0
        out -= (m2 / 2.0) ** 2 / 2.0
    return out


def softmax_expand(x, order):
    n = len(x)
    y = x - x.mean()
    m2 = np.mean(y ** 2)
    m3 = np.mean(y ** 3)
    w = 1.0 + y
    if order >= 2:
        w += (y ** 2 - m2) / 2.0
    if order >= 3:
        w += y ** 3 / 6.0 - m3 / 6.0 - m2 * y / 2.0
    return w / n


# ============================================================
# 1 & 2. 级数误差与非负性
# ============================================================
scales = np.linspace(0.05, 4.0, 80)
err_lse = {1: [], 2: [], 3: []}
err_sm = {1: [], 2: [], 3: []}
neg_count = {1: 0, 2: 0, 3: 0}
m = 16

for s in scales:
    x = s * rng.normal(size=m)
    exact_lse = logsumexp(x)
    exact_sm = softmax(x)
    for order in (1, 2, 3):
        err_lse[order].append(abs(logsumexp_expand(x, order) - exact_lse))
        approx = softmax_expand(x, order)
        err_sm[order].append(np.max(np.abs(approx - exact_sm)))
        if np.any(approx < 0):
            neg_count[order] += 1

print("[1] logsumexp 展开：scale=1 时一/二/三阶误差 "
      f"{err_lse[1][16]:.2e} / {err_lse[2][16]:.2e} / {err_lse[3][16]:.2e}")
print("[2] softmax 展开：scale=1 时一/二/三阶最大误差 "
      f"{err_sm[1][16]:.2e} / {err_sm[2][16]:.2e} / {err_sm[3][16]:.2e}")
print(f"    截断后出现负分量的尺度数（共 {len(scales)} 个）："
      f"一阶 {neg_count[1]}，二阶 {neg_count[2]}，三阶 {neg_count[3]}")

x_demo = np.array([2.4, 1.1, 0.2, -0.4, -1.0, -1.6, -2.0, -2.5])
exact_demo = softmax(x_demo)

# ============================================================
# 3. Attention 近似误差
# ============================================================
d, n = 8, 24


def attention_outputs(q, K, V):
    logits = K @ q
    a = softmax(logits)
    exact = V.T @ a
    # 一阶（VaLA）
    kbar = K.mean(axis=0)
    vbar = V.mean(axis=0)
    M = (V.T @ K) / n - np.outer(vbar, kbar)
    first = vbar + M @ q
    # 二阶：逐 Token softmax 展开
    y = logits - logits.mean()
    m2 = np.mean(y ** 2)
    w2 = 1.0 / n * (1.0 + y + (y ** 2 - m2) / 2.0)
    second = V.T @ w2 / w2.sum()
    return exact, first, second


q0 = rng.normal(size=d)
K0 = rng.normal(size=(n, d))
V0 = rng.normal(size=(n, d))
q_scales = np.linspace(0.05, 1.2, 40)
err1, err2 = [], []
for s in q_scales:
    exact, first, second = attention_outputs(s * q0, K0, V0)
    denom = np.linalg.norm(exact) + 1e-12
    err1.append(np.linalg.norm(first - exact) / denom)
    err2.append(np.linalg.norm(second - exact) / denom)
print(f"[3] attention 相对误差（scale=0.5）：一阶 {err1[15]:.3f}，二阶 {err2[15]:.3f}；"
      "二阶仅在较小 logit 区间更准，继续增大会因负分量而失效")

# ============================================================
# 绘图
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

ax = axes[0]
for order, style in zip((1, 2, 3), ("-", "--", ":")):
    ax.semilogy(scales, err_lse[order], style, lw=2, label=f"{order} 阶")
ax.set_xlabel("logit 尺度 s（x ~ s·N(0,1)）")
ax.set_ylabel("|近似 - 精确|")
ax.set_title("(A) logsumexp 展开误差")
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1]
xpos = np.arange(len(x_demo))
ax.bar(xpos - 0.2, exact_demo, 0.4, label="精确 Softmax")
ax.bar(xpos + 0.2, softmax_expand(x_demo, 2), 0.4, label="二阶展开")
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(xpos)
ax.set_xticklabels([f"{v:.1f}" for v in x_demo], fontsize=8)
ax.set_xlabel("logit 值")
ax.set_ylabel("权重")
ax.set_title("(B) 二阶展开：和仍为 1，但出现负分量")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3, axis="y")

ax = axes[2]
ax.semilogy(q_scales, err1, lw=2, label="一阶（VaLA）")
ax.semilogy(q_scales, err2, lw=2, label="二阶（线性注意力）")
ax.set_xlabel("Query 尺度 s")
ax.set_ylabel("相对误差")
ax.set_title("(C) 二阶近似仅在小 logit 区间更准")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_05_softmax_taylor.png", dpi=150, bbox_inches="tight")
plt.show()
