# -*- coding: utf-8 -*-
"""
三元组抽取：半指针-半标注的联合分解与 p^n 校准
（苏剑林《用bert4keras做三元组抽取》 https://spaces.ac.cn/archives/7161）

联合分布按链式法则分解
    p(s,o,pred|x) = p(s|x) * p(o,pred|x,s)，
第一因子由首/尾两个独立 Bernoulli（"半指针"）给出：
    p(s=(i,j)|x) = sigma_start(i) * sigma_end(j),  i <= j，
第二因子在 s 的表示做条件 LayerNorm 后再预测 o 的首尾与关系类别。

半指针头不是归一化分布：它是 2L 个独立 Bernoulli，期望预测跨度数等于
(Σ_i p_start(i))(Σ_j p_end(j))。初始 p≈0.5 时期望跨度数远超 1，这正是
类别失衡的来源。文章把输出概率改成 p^n 来校准：
    -t log p^n = -n t log p        （正类梯度放大约 n 倍）
    -(1-t) log(1-p^n)             （易分负类梯度按 n p^{n-1}(1-p)/(1-p^n) 压低）
p^n 是单调变换，不改变排序（AUC 不变），但会把决策阈值从 0.5 移到 0.5^{1/n}。

本脚本量化：半指针的期望跨度数、p^n 的梯度权重与阈值重标定、F1 不变性，
以及半指针头相对 L^2 类跨度 softmax 的参数节省。

运行：python ch21_triple_pointer.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(7161)
out_dir = os.path.dirname(os.path.abspath(__file__))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ----------------------------------------------------------------------
# 1. 半指针头的期望跨度数（不是概率，是计数）
# ----------------------------------------------------------------------
L = 16
z_start = rng.normal(0.0, 1.0, L)
z_end = rng.normal(0.0, 1.0, L)
p_start = sigmoid(z_start)
p_end = sigmoid(z_end)


def expected_spans(ps, pe):
    """合法跨度 i<=j 的期望个数：Σ_{i<=j} p_s(i) p_e(j)。"""
    return np.triu(np.outer(ps, pe), 0).sum()


exp_pairs_init = expected_spans(p_start, p_end)
exp_ordered_init = p_start.sum() * p_end.sum()

# 训练后 logits 整体下移，模拟稀疏正类
p_start_t = sigmoid(z_start - 3.0)
p_end_t = sigmoid(z_end - 3.0)
exp_pairs_trained = expected_spans(p_start_t, p_end_t)

print("=== 半指针头的期望跨度数（L=16） ===")
print("初始 p_start、p_end 均值：%.4f / %.4f" % (p_start.mean(), p_end.mean()))
print("初始期望合法跨度数（i<=j）= %.4f（理想约 1），有序对 (Σp_s)(Σp_e) = %.4f"
      % (exp_pairs_init, exp_ordered_init))
print("训练后 p_start、p_end 均值：%.4f / %.4f" % (p_start_t.mean(), p_end_t.mean()))
print("训练后期望合法跨度数 = %.4f" % exp_pairs_trained)

# ----------------------------------------------------------------------
# 2. p^n 的梯度权重与阈值重标定
# ----------------------------------------------------------------------
print("\n=== p^n 校准的梯度账本 ===")
for n in [1, 2, 3]:
    p = 0.05
    pn = p ** n
    # 负类梯度相对原损失的比值： n p^{n-1}(1-p) / (1 - p^n)
    ratio_neg = n * p ** (n - 1) * (1.0 - p) / (1.0 - pn)
    print("n=%d：p=0.05 -> p^n=%.6f，正类梯度倍率 %d，负类梯度比 %.6f（%.2f%%），阈值 %.6f"
          % (n, pn, n, ratio_neg, 100.0 * ratio_neg, 0.5 ** (1.0 / n)))
print("p=0.5 时负类梯度比（n=3）：%.6f" % (3 * 0.5 ** 2 * 0.5 / (1 - 0.5 ** 3)))

# ----------------------------------------------------------------------
# 3. 单调变换不改变排序：AUC 不变、最优 F1 不变
# ----------------------------------------------------------------------
N = 4000
y = (rng.random(N) < 0.05).astype(int)
scores = 2.5 * y - 2.5 + rng.normal(0.0, 1.0, N)
probs = sigmoid(scores)


def auc_score(score, label):
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    n_pos = label.sum()
    n_neg = len(label) - n_pos
    return (ranks[label == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def f1_at(prob, threshold):
    pred = (prob >= threshold).astype(int)
    tp = np.sum((pred == 1) & (y == 1))
    fp = np.sum((pred == 1) & (y == 0))
    fn = np.sum((pred == 0) & (y == 1))
    return 2.0 * tp / (2.0 * tp + fp + fn)


auc_1 = auc_score(probs, y)
auc_3 = auc_score(probs ** 3, y)

f1_base = f1_at(probs, 0.5)
f1_fixed = f1_at(probs ** 3, 0.5)
# 与 n=3、阈值 0.5 等价的原概率阈值是 0.5^{1/3}
f1_equiv = f1_at(probs, 0.5 ** (1.0 / 3.0))

grid = np.linspace(0.001, 0.999, 999)
best_base = max(f1_at(probs, t) for t in grid)
best_cube = max(f1_at(probs ** 3, t ** 3) for t in grid)

print("\n=== p^n 不改变排序 ===")
print("AUC：n=1 为 %.6f，n=3 为 %.6f" % (auc_1, auc_3))
print("F1@0.5：n=1 为 %.6f；n=3 直接取 0.5 为 %.6f；n=1 取等价阈值 0.5^{1/3}=%.6f 为 %.6f"
      % (f1_base, f1_fixed, 0.5 ** (1.0 / 3.0), f1_equiv))
print("对应阈值下的最优 F1：n=1 为 %.6f，n=3 为 %.6f" % (best_base, best_cube))
print("固定阈值 0.5 下预测为正的个数：n=1 为 %d，n=3 为 %d"
      % (np.sum(probs >= 0.5), np.sum(probs ** 3 >= 0.5)))

# ----------------------------------------------------------------------
# 4. 参数量：半指针头 vs L^2 类跨度 softmax
# ----------------------------------------------------------------------
L_big, d_big, K = 64, 768, 50
n_pointer = 2 * L_big * (d_big + 1) + K * d_big
n_span_softmax = (L_big * (L_big + 1) // 2) * (d_big + 1) + K * d_big
print("\n=== 参数量（L=64, d=768, K=50） ===")
print("半指针头：%d" % n_pointer)
print("跨度 softmax：%d（%.2f 倍）" % (n_span_softmax, n_span_softmax / n_pointer))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

ax = axes[0]
bias = np.linspace(-4.0, 4.0, 200)
ps_grid = sigmoid(z_start[None, :] + bias[:, None])
pe_grid = sigmoid(z_end[None, :] + bias[:, None])
expected = np.array([expected_spans(ps_grid[k], pe_grid[k]) for k in range(len(bias))])
ax.semilogy(bias, expected, color="#2b6cb0", lw=2)
ax.axhline(1.0, color="#2f855a", ls="--", lw=1.2, label="理想值 1")
ax.axvline(0.0, color="#c53030", ls=":", lw=1.2, label="初始 bias=0")
ax.axvline(-3.0, color="#805ad5", ls=":", lw=1.2, label="训练后 bias=-3")
ax.set_xlabel("logit 偏置")
ax.set_ylabel("期望跨度数 $(\\sum p_s)(\\sum p_e)$")
ax.set_title("半指针是计数而非分布：初始超发")
ax.legend(fontsize=8)
ax.grid(alpha=0.25, which="both")

ax = axes[1]
pgrid = np.linspace(0.005, 0.95, 400)
for n, color in [(1, "#2b6cb0"), (2, "#c53030"), (3, "#2f855a")]:
    ratio = n * pgrid ** (n - 1) / (1.0 - pgrid ** n)
    ax.semilogy(pgrid, ratio, color=color, lw=2, label="$n=%d$" % n)
ax.set_xlabel("原始概率 $p$")
ax.set_ylabel("负类梯度比 $n p^{n-1}(1-p)/(1-p^n)$")
ax.set_title("$p^n$ 压低易分负类、放大正类")
ax.legend(fontsize=8)
ax.grid(alpha=0.25, which="both")

ax = axes[2]
tgrid = np.linspace(0.02, 0.98, 400)
ax.plot(tgrid, [f1_at(probs, t) for t in tgrid], color="#2b6cb0", lw=2, label="$p$")
ax.plot(tgrid, [f1_at(probs ** 3, t ** 3) for t in tgrid], color="#c53030",
        lw=2, ls="--", label="$p^3$（折算到原阈值）")
ax.axvline(0.5, color="#805ad5", ls="--", lw=1.2, label="阈值 0.5")
ax.set_xlabel("折算到原始概率的阈值")
ax.set_ylabel("F1")
ax.set_title("两条 F1 曲线完全重合：只换标尺")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_04_21_triple_pointer.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_04_21_triple_pointer.png")
