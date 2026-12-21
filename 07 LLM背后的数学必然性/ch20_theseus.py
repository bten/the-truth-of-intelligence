"""BERT-of-Theseus：随机模块替换 = 2^L 个子网络的均匀混合。

把 6 层 Predecessor 切成 L=3 个模块（每个 2 层），Successor 每层对应一个模块。
训练时对每个模块独立采样 eps_m ~ Bernoulli(1/2)，前向为

    h_m = eps_m P_m(h_{m-1}) + (1-eps_m) S_m(h_{m-1}),

只更新 Successor。本脚本用可精确枚举的仿射模块核对这一目标的结构：

1) 替换目标 J = E_eps[L] 严格等于 2^3=8 个子网络的均匀平均（蒙特卡洛核对）；
2) 每个模块在 8 个子网络中被选中的次数恒为 4，训练覆盖所有上下文；
3) 2000 步随机替换后，8 种上下文全部出现，每个模块约一半步数被训练；
4) 6→3 层的参数/FLOP 账本，以及"1 个任务损失"替代"1+3 个蒸馏损失"。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(7575)

L = 3
# 教师模块 P_m(h) = a_m h + b_m；学生模块 S_m(h) = c_m h + d_m
a = np.array([1.2, -0.8, 0.6])
b = np.array([0.1, 0.2, -0.1])
c = np.array([0.5, 0.5, 0.5])
d = np.array([0.0, 0.0, 0.0])

x_batch = np.linspace(-1.0, 1.0, 16)
y_star = np.sin(2.0 * x_batch)          # 下游任务目标（与模块参数无关）


def chain_output(mask, c_vec, d_vec):
    h = x_batch.copy()
    for m in range(L):
        if mask[m]:
            h = a[m] * h + b[m]
        else:
            h = c_vec[m] * h + d_vec[m]
    return h


def loss_of(mask, c_vec=c, d_vec=d):
    out = chain_output(mask, c_vec, d_vec)
    return float(np.mean((out - y_star) ** 2))


# ---------- 1. 精确枚举 vs 蒙特卡洛 ----------
masks = np.array([[int(v) for v in np.binary_repr(k, L)] for k in range(2 ** L)])
exact_losses = np.array([loss_of(m) for m in masks])
J_exact = exact_losses.mean()

N_MC = 200000
mc_masks = rng.random((N_MC, L)) < 0.5
mc_losses = np.array([loss_of(m) for m in mc_masks])
J_mc = mc_losses.mean()
print(f"sub-networks = 2^{L} = {2**L}")
print(f"J_exact = {J_exact:.9f}   J_MC({N_MC}) = {J_mc:.9f}   |diff| = {abs(J_exact-J_mc):.3e}")
print("per-mask loss:", np.round(exact_losses, 5).tolist())

# ---------- 2. 每个模块的上下文计数 ----------
active = masks.sum(axis=0)
print("module active contexts (out of 8):", active.tolist())
# 每个模块被选中时，其余两个模块的 4 种组合都出现
for m in range(L):
    others = [k for k in range(L) if k != m]
    ctx = masks[masks[:, m] == 1][:, others]
    print(f"module {m+1}: {len(ctx)} contexts, unique={len(np.unique(ctx, axis=0))}")

# ---------- 3. 随机替换的覆盖与选择频率 ----------
STEPS = 2000
draws = rng.random((STEPS, L)) < 0.5
context_ids = draws.dot(1 << np.arange(L)[::-1])
counts = np.bincount(context_ids, minlength=2 ** L)
module_counts = draws.sum(axis=0)
print("context counts over", STEPS, "steps:", counts.tolist())
print("module selection counts:", module_counts.tolist(),
      " expected:", [STEPS // 2] * L)
print(f"min context count = {counts.min()}  max = {counts.max()}")
print(f"P(a fixed context never visited) = {(1-1/2**L)**STEPS:.3e}")

# ---------- 4. 压缩账本 ----------
H = 8
teacher_params = (1 * H + H) + 4 * (H * H + H) + (H * 1 + 1)
student_params = (1 * H + H) + (H * H + H) + (H * 1 + 1)
teacher_flops = 6 * H * H
student_flops = 3 * H * H
print(f"params: teacher={teacher_params}  student={student_params}  "
      f"ratio={student_params/teacher_params:.4f}")
print(f"FLOPs per token: teacher~{teacher_flops}  student~{student_flops}  "
      f"ratio={student_flops/teacher_flops:.4f}")
print(f"loss terms: Theseus=1 task loss, intermediate-KD=1+{L}={1+L}")

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
ax.bar(range(2 ** L), exact_losses, color="#2b6cb0", width=0.6)
ax.axhline(J_exact, color="k", ls="--", label=f"$J$ exact = {J_exact:.4f}")
ax.axhline(J_mc, color="#c53030", ls=":", label=f"MC = {J_mc:.4f}")
ax.set_xticks(range(2 ** L))
ax.set_xticklabels([format(k, f"0{L}b") for k in range(2 ** L)], fontsize=8)
ax.set_xlabel("mask (1 = teacher module)")
ax.set_ylabel("task loss")
ax.set_title(r"Replacement objective $=\frac{1}{2^L}\sum_{\epsilon}L(\epsilon)$")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
ax.bar(range(2 ** L), counts, color="#2f855a", width=0.6)
ax.axhline(STEPS / 2 ** L, color="k", ls="--", label=f"{STEPS//2**L} expected")
ax.set_xticks(range(2 ** L))
ax.set_xticklabels([format(k, f"0{L}b") for k in range(2 ** L)], fontsize=8)
ax.set_xlabel("visited mask")
ax.set_ylabel("visits in 2000 steps")
ax.set_title("All $2^L$ contexts are covered")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)

ax = axes[2]
labels = ["params", "FLOPs/token", "loss terms"]
teacher_vals = [teacher_params, teacher_flops, 1 + L]
student_vals = [student_params, student_flops, 1]
xpos = np.arange(3)
ax.bar(xpos - 0.18, teacher_vals, 0.36, label="Predecessor / KD", color="#805ad5")
ax.bar(xpos + 0.18, student_vals, 0.36, label="Successor / Theseus", color="#dd6b20")
ax.set_xticks(xpos)
ax.set_xticklabels(labels)
ax.set_yscale("log")
ax.set_title("Compression ledger")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_07_20_theseus.png", dpi=150, bbox_inches="tight")
print("saved fig_07_20_theseus.png")
