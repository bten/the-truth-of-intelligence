# -*- coding: utf-8 -*-
"""
多任务 baseline 的两个要点：梯度量级归一化 与 指派后处理

参考：苏剑林《bert4keras在手，baseline我有：CLUE基准代码》
      https://spaces.ac.cn/archives/8739

要点一：多任务直接相加损失时，梯度量级由"数值尺度最大的任务"决定。
  设第 k 个任务的梯度为 g_k，朴素更新是 sum_k g_k；
  若 ||g_k|| 相差几个数量级，小任务几乎不更新。
  把每个任务的梯度归一化后再加权，即 sum_k g_k / ||g_k||，
  每个任务对更新的贡献就被拉平（这与多任务"行梯度之事"的思路一致）。

要点二：CHID 这类"m 个空位、n 个候选、答案不重复"的任务，
  逐项取最大会导致重复答案；正确做法是解指派问题
      max  sum_{i,j} S_ij x_ij,  s.t. 每行/每列各选一个，
  即 scipy.optimize.linear_sum_assignment（匈牙利算法）。

运行：python ch13_multitask_baseline.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from scipy.optimize import linear_sum_assignment

plt.rcParams["axes.unicode_minus"] = False
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(7)
out_dir = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 1. 多任务线性回归：任务的特征尺度差 10^0 ~ 10^2
# ----------------------------------------------------------------------
K, d, n = 5, 20, 300
scales = np.array([1.0, 1.8, 3.2, 5.6, 10.0])
w_star = rng.normal(size=d)
Xs, ys, gnorm = [], [], []
for s in scales:
    Xk = rng.normal(size=(n, d)) * s
    # 每个任务的"最优解"略有冲突：共享主干无法同时满足全部任务
    wk = w_star + 0.6 * rng.normal(size=d)
    yk = Xk @ wk + 0.1 * s * rng.normal(size=n)
    Xs.append(Xk)
    ys.append(yk)
    gnorm.append(np.linalg.norm(2 * Xk.T @ (Xk @ w_star - yk) / n))
gnorm = np.array(gnorm)
print("=== 多任务梯度量级（特征尺度 %.1f ~ %.1f）===" % (scales[0], scales[-1]))
print("各任务初始梯度范数：", np.round(gnorm, 2))
print("最大/最小 = %.1fx，朴素求和时小任务的权重只有 %.2f%%"
      % (gnorm.max() / gnorm.min(), 100 * gnorm.min() / gnorm.sum()))

def train(mode, steps=1500, lr=0.002):
    w = np.zeros(d)
    hist = np.zeros((steps, K))
    for t in range(steps):
        gs = [2 * X.T @ (X @ w - y) / n for X, y in zip(Xs, ys)]
        if mode == "naive":
            g = sum(gs)
        else:                                    # 梯度归一化，并把总尺度拉回平均任务
            g = sum(gk / (np.linalg.norm(gk) + 1e-12) for gk in gs) / K
            g = g * np.mean([np.linalg.norm(gk) for gk in gs])
        w -= lr * g
        for k in range(K):
            hist[t, k] = np.linalg.norm(Xs[k] @ w - ys[k]) / np.linalg.norm(ys[k])
    return w, hist

w_naive, h_naive = train("naive")
w_norm, h_norm = train("norm")
print("\n=== 1500 步后的相对误差（||Xw-y|| / ||y||）===")
for k in range(K):
    print("任务%d（尺度%4.1f）：朴素 %.4f，归一化 %.4f"
          % (k + 1, scales[k], h_naive[-1, k], h_norm[-1, k]))
print("朴素方案的最差/最好误差比 = %.1fx；归一化后 = %.1fx"
      % (h_naive[-1].max() / h_naive[-1].min(), h_norm[-1].max() / h_norm[-1].min()))
print("\n=== 收敛速度的差别（同一学习率）===")
print("第 100 步的相对误差：朴素 %s" % np.round(h_naive[99], 4))
print("第 100 步的相对误差：归一化 %s" % np.round(h_norm[99], 4))
print("小任务的相对误差被大任务压制：任务1 朴素 %.3f vs 归一化 %.3f"
      % (h_naive[-1, 0], h_norm[-1, 0]))

# ----------------------------------------------------------------------
# 2. 指派问题：贪心 vs 匈牙利
# ----------------------------------------------------------------------
print("\n=== 多空位选择题的后处理 ===")
m_slot, n_cand = 8, 10
acc_greedy, acc_hung, dup_greedy, dup_hung = [], [], [], []
for _ in range(500):
    truth = rng.choice(n_cand, size=m_slot, replace=False)
    S = rng.normal(size=(m_slot, n_cand)) * 0.8
    S[np.arange(m_slot), truth] += 1.5          # 正确答案有优势，但不绝对
    greedy = S.argmax(1)
    rows, cols = linear_sum_assignment(-S)
    acc_greedy.append(np.mean(greedy == truth))
    acc_hung.append(np.mean(cols == truth))
    dup_greedy.append(m_slot - len(set(greedy)))
    dup_hung.append(m_slot - len(set(cols)))
print("贪心 argmax：准确率 %.4f，平均重复答案数 %.2f"
      % (np.mean(acc_greedy), np.mean(dup_greedy)))
print("匈牙利算法：准确率 %.4f，平均重复答案数 %.2f"
      % (np.mean(acc_hung), np.mean(dup_hung)))
print("后处理带来的准确率提升：%.2f 个百分点"
      % (100 * (np.mean(acc_hung) - np.mean(acc_greedy))))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
for k in range(K):
    axes[0].plot(h_naive[:, k], ls="--", lw=1,
                 color=plt.cm.viridis(k / (K - 1)), alpha=0.6)
    axes[0].plot(h_norm[:, k], lw=1.6,
                 color=plt.cm.viridis(k / (K - 1)), label="任务%d" % (k + 1))
axes[0].set_xlabel("训练步数")
axes[0].set_ylabel("相对误差")
axes[0].set_xlim(0, 400)
axes[0].set_yscale("log")
axes[0].set_title("虚线=朴素求和，实线=梯度归一化")
axes[0].legend(fontsize=8, ncol=2)
axes[0].grid(alpha=0.3)

axes[1].bar(["贪心", "匈牙利"], [np.mean(acc_greedy), np.mean(acc_hung)],
            color=["#8c8c8c", "#2b6cb0"])
for i, v in enumerate([np.mean(acc_greedy), np.mean(acc_hung)]):
    axes[1].text(i, v, "%.3f" % v, ha="center", va="bottom")
axes[1].set_ylabel("空位填对率")
axes[1].set_title("答案不重复约束：指派比逐项取最大更准")
axes[1].set_ylim(0, 1)
axes[1].grid(alpha=0.3, axis="y")

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_13_multitask_baseline.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_13_multitask_baseline.png")
