# -*- coding: utf-8 -*-
"""策略梯度与零阶优化为什么指向同一个更新方向。

对 argmax 型目标 R(theta)=r(y_t, argmax_y p_theta(y|x))：
  - 策略梯度先把 argmax 换成可导的 sum_y p_theta(y|x) r(y_t,y)，再对
        J(theta)=sum_y p_theta(y|x) r(y_t,y)
    求梯度，得到 E[r * grad log p]；
  - 零阶优化按  grad~ R = E_u[(R(theta+eps*u)-R(theta))/eps * u] 估计，
    把 u 空间按 argmax 结果分区后用示性函数近似 p_{theta+eps*u}，
    泰勒展开即得同一个策略梯度。

本脚本用 3 类 softmax、低温度 tau 逼近 argmax，数值比较两者：
  1) 光滑目标下零阶梯度的方差随基线 b 的变化；
  2) argmax 目标下零阶梯度与策略梯度的余弦相似度随 eps 的变化；
  3) 策略梯度的解析式与有限差分的一致性。

运行：python ch05_policy_gradient_zeroth.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(7737)

# ---------------- 光滑目标：验证零阶梯度就是普通梯度 ----------------
# f(theta) = 100 + 0.5 * theta^T A theta，常数 100 用来暴露“无基线”的方差
A = np.diag([1.0, 3.0, 0.5])
theta0 = np.array([0.7, -0.4, 0.9])


def f_smooth(th):
    if th.ndim == 1:
        return 100.0 + 0.5 * th @ A @ th
    return 100.0 + 0.5 * np.einsum("ij,jk,ik->i", th, A, th)


def grad_smooth(th):
    return A @ th


eps_s = 1e-3
M = 200000
u = rng.normal(size=(M, 3))
vals = f_smooth(theta0 + eps_s * u)
zo_nobase = (vals[:, None] * u).mean(0) / eps_s
zo_base = ((vals - f_smooth(theta0))[:, None] * u).mean(0) / eps_s
g_true = grad_smooth(theta0)
rel_nobase = np.linalg.norm(zo_nobase - g_true) / np.linalg.norm(g_true)
rel_base = np.linalg.norm(zo_base - g_true) / np.linalg.norm(g_true)
# 单样本方差（只保留 u 的第一维做标量统计）
var_nobase = np.var(vals * u[:, 0] / eps_s)
var_base = np.var((vals - f_smooth(theta0)) * u[:, 0] / eps_s)
print("[光滑目标] 无基线相对误差=%.4e，f(theta) 基线相对误差=%.4e"
      % (rel_nobase, rel_base))
print("[光滑目标] 单样本方差比 无基线/有基线=%.3e" % (var_nobase / var_base))

# ---------------- argmax 目标：策略梯度 vs 零阶梯度 ----------------
tau = 0.1                       # 小温度，使 softmax 逼近 argmax
theta = np.array([0.06, -0.03, 0.0])   # 靠近类别 0 与 2 的决策边界
reward = np.array([1.0, 0.2, -0.5])     # 真实标签为 0 时的打分


def probs(th):
    z = th / tau
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def J_soft(th):
    return probs(th) @ reward


def pg_analytic(th):
    p = probs(th)
    return p * (reward - p @ reward) / tau


def R_argmax(th):
    """逐行 argmax；th 形状 (M,3)，返回 M 个奖励。"""
    return reward[np.argmax(th / tau, axis=1)]


# 解析式与有限差分核对
h = 1e-6
g_fd = np.zeros(3)
for k in range(3):
    e = np.zeros(3); e[k] = h
    g_fd[k] = (J_soft(theta + e) - J_soft(theta - e)) / (2 * h)
g_pg = pg_analytic(theta)
print("[策略梯度] 解析与有限差分相对误差=%.3e，余弦=%.8f"
      % (np.linalg.norm(g_pg - g_fd) / np.linalg.norm(g_fd),
         g_pg @ g_fd / (np.linalg.norm(g_pg) * np.linalg.norm(g_fd))))

# 零阶梯度：M 次参数空间采样
eps_list = [0.02, 0.05, 0.1, 0.2]
cos_list, rel_list, norm_list = [], [], []
for eps in eps_list:
    uu = rng.normal(size=(M, 3))
    val = R_argmax(theta + eps * uu)
    zo = (val[:, None] * uu).mean(0) / eps
    cos = zo @ g_pg / (np.linalg.norm(zo) * np.linalg.norm(g_pg))
    rel = np.linalg.norm(zo - g_pg) / np.linalg.norm(g_pg)
    norm_ratio = np.linalg.norm(zo) / np.linalg.norm(g_pg)
    cos_list.append(cos); rel_list.append(rel); norm_list.append(norm_ratio)
    print("[argmax] eps=%.2f  余弦=%.6f  相对误差=%.4f  模长比=%.4f"
          % (eps, cos, rel, norm_ratio))

# ---------------- 作图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))

ax = axes[0]
ax.scatter(u[:3000, 0], vals[:3000] * u[:3000, 0] / eps_s, s=3, alpha=0.35,
           label="no baseline")
ax.scatter(u[:3000, 0], (vals[:3000] - f_smooth(theta0)) * u[:3000, 0] / eps_s,
           s=3, alpha=0.35, label="baseline $f(\\theta)$")
ax.set_xlabel("$u_1$"); ax.set_ylabel("single-sample estimator")
ax.set_title("(a) smooth $f$: baseline kills the $100/\\epsilon$ noise")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(eps_list, cos_list, "o-", label="cosine with policy gradient")
ax.set_xlabel("$\\epsilon$"); ax.set_ylabel("cosine")
ax.set_title("(b) argmax objective: $\\tilde{\\nabla}R$ vs policy gradient")
ax.grid(alpha=0.3); ax.legend(fontsize=8)

ax = axes[2]
ax.bar(["policy grad", "zero-order\n$\\epsilon=0.1$"], [1.0, cos_list[2]],
       color=["tab:blue", "tab:orange"])
ax.set_ylim(0, 1.05); ax.set_ylabel("alignment (cosine)")
ax.set_title("(c) two roads, one direction")
for i, v in enumerate([1.0, cos_list[2]]):
    ax.text(i, v + 0.02, "%.4f" % v, ha="center", fontsize=9)
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_06_05_zeroth_order.png", dpi=150, bbox_inches="tight")
plt.close()
print("图片已保存: fig_06_05_zeroth_order.png")
