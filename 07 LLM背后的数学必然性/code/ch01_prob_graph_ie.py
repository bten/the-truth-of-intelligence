# -*- coding: utf-8 -*-
"""全局归一化 vs 局部归一化：信息抽取概率图的数学结构

比较两种打分方式：
1. 在所有候选跨度上做一次 softmax（全局归一化），概率之和为 1；
2. 每个位置独立做 sigmoid（局部归一化/半指针半标注），可输出多个正标签，
   但总质量不再是 1。
同时验证因子分解 P(s,o,p)=P(s)P(o|s)P(p|s,o) 的精确归一性。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(11)

# ---------- 1. 全局 softmax vs 局部 sigmoid ----------
n = 8
spans = [(i, j) for i in range(n) for j in range(i, n)]
m = len(spans)
scores = rng.normal(size=m)

p_global = np.exp(scores - scores.max())
p_global /= p_global.sum()
p_local = 1.0 / (1.0 + np.exp(-scores))

print("候选跨度数 =", m)
print("全局 softmax 总质量 =", f"{p_global.sum():.10f}")
print("局部 sigmoid 总质量 =", f"{p_local.sum():.10f}")
print("sigmoid 平均每个位置正标签数 =", f"{p_local.mean():.10f}")

# Jacobian：全局 softmax 有非对角耦合，sigmoid 只有对角
J_global = np.diag(p_global) - np.outer(p_global, p_global)
J_local = np.diag(p_local * (1 - p_local))
off_global = np.linalg.norm(J_global - np.diag(np.diag(J_global)))
off_local = np.linalg.norm(J_local - np.diag(np.diag(J_local)))
print("全局 softmax 雅可比非对角 Frobenius 范数 =", f"{off_global:.10f}")
print("局部 sigmoid 雅可比非对角 Frobenius 范数 =", f"{off_local:.10f}")

# ---------- 2. 因子分解的精确归一性 ----------
# 小规模可枚举：3 个候选 s、3 个候选 o、4 种关系 p
ns, no, npred = 3, 3, 4
P_s = rng.random(ns)
P_s /= P_s.sum()
P_o = rng.random((ns, no))
P_o /= P_o.sum(axis=1, keepdims=True)
P_p = rng.random((ns, no, npred))
P_p /= P_p.sum(axis=2, keepdims=True)

total = 0.0
for i in range(ns):
    for j in range(no):
        for k in range(npred):
            total += P_s[i] * P_o[i, j] * P_p[i, j, k]
print("因子分解总质量 =", f"{total:.15f}")
print("因子分解归一误差 =", f"{abs(total-1.0):.3e}")

# 联合 softmax 在同一三元组空间上归一
joint_scores = rng.normal(size=(ns, no, npred))
joint = np.exp(joint_scores - joint_scores.max())
joint /= joint.sum()
print("联合 softmax 总质量 =", f"{joint.sum():.10f}")

# 参数量对比：联合表 vs 因子分解
print("联合表参数 =", ns * no * npred)
print("因子分解参数 =", ns + ns * no + ns * no * npred)

# ---------- 3. 作图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

ax = axes[0]
ax.bar(["global\nsoftmax", "local\nsigmoid"], [p_global.sum(), p_local.sum()],
       color=["tab:blue", "tab:orange"])
ax.axhline(1.0, color="k", ls="--", lw=1)
ax.set_ylabel("sum of scores")
ax.set_title("global normalizes; local does not")

ax = axes[1]
im = ax.imshow(J_global, cmap="RdBu_r", vmin=-0.03, vmax=0.03)
ax.set_title("global softmax Jacobian")
ax.set_xlabel("candidate span")
ax.set_ylabel("candidate span")
plt.colorbar(im, ax=ax, fraction=0.046)

ax = axes[2]
ax.bar(["global\nsoftmax", "local\nsigmoid"], [off_global, off_local],
       color=["tab:blue", "tab:orange"])
ax.set_ylabel("off-diagonal Jacobian norm")
ax.set_title("coupling across candidates")

plt.tight_layout()
plt.savefig("fig_07_01_prob_graph_ie.png", dpi=150, bbox_inches="tight")
print("saved fig_07_01_prob_graph_ie.png")
