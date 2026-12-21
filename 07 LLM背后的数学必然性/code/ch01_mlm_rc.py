# -*- coding: utf-8 -*-
"""
基于 MLM 的阅读理解：条件独立假设何时恰好成立
（苏剑林《"非自回归"也不差：基于MLM的阅读理解问答》 https://spaces.ac.cn/archives/7148）

MLM 生成把答案的 m 个槽位一次性并行预测：
    q(y|x) = Π_{t=1}^m q(y_t|x)。
这是比自回归 p(y|x)=Π p(y_t|x,y_<t) 强得多的假设。它何时不损失信息？
若真实条件分布 p(y|x) 本身就是点质量（答案唯一），则
    KL(p||q) = 0，
因子化形式可以精确表示它；若答案不唯一（例如两条合法顺序），真实分布
有相关性，因子化只能保留边缘，必然在非法组合上分配质量。

本脚本量化：
1) 唯一答案时 KL=0；两条答案时 KL=ln2；语法只允许 3/9 个二元组时 KL=ln3，
   且 2/3 的概率落在非法答案上；
2) 自回归误差按 1-(1-δ)^m 复合，MLM 一次预测的 TV 只有 δ；
3) 一轮坐标式（Gibbs）重预测就能把相关性补回来，TV 从 0.5 降到 0；
4) 并行度与前向次数：m 个槽位一次前向 vs m 次前向。

运行：python ch01_mlm_rc.py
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

out_dir = os.path.dirname(os.path.abspath(__file__))


def kl(p, q):
    mask = p > 0
    return np.sum(p[mask] * np.log(p[mask] / q[mask]))


# ----------------------------------------------------------------------
# 1. 因子化何时恰好成立
# ----------------------------------------------------------------------
# 状态顺序：AA, AB, BA, BB
p_point = np.array([0.0, 1.0, 0.0, 0.0])       # 答案唯一：AB
q_point = np.array([0.0, 1.0, 0.0, 0.0])
kl_point = kl(p_point, q_point)

p_two = np.array([0.0, 0.5, 0.5, 0.0])         # 两条合法答案：AB / BA
q_two = np.full(4, 0.25)                       # 边缘各 0.5，因子化后 0.25
kl_two = kl(p_two, q_two)

# 语法只允许 AB, BC, CA（3x3 状态，均匀 1/3）
valid = [(0, 1), (1, 2), (2, 0)]
p_gram = np.zeros(9)
for i, j in valid:
    p_gram[3 * i + j] = 1.0 / 3.0
q_gram = np.full(9, 1.0 / 9.0)
kl_gram = kl(p_gram, q_gram)
invalid_mass = q_gram[[k for k in range(9) if (k // 3, k % 3) not in valid]].sum()

print("=== 因子化的 KL ===")
print("唯一答案：KL = %.3e" % kl_point)
print("两条答案：KL = %.6f（ln2 = %.6f）" % (kl_two, np.log(2.0)))
print("语法约束 3/9：KL = %.6f（ln3 = %.6f），非法答案质量 = %.6f"
      % (kl_gram, np.log(3.0), invalid_mass))

# ----------------------------------------------------------------------
# 2. 误差累积：自回归的复合 vs MLM 的一次
# ----------------------------------------------------------------------
m = 10
deltas = [0.02, 0.05, 0.10]
print("\n=== 误差累积（m=%d） ===" % m)
for d in deltas:
    ar = 1.0 - (1.0 - d) ** m
    print("单步 TV=%.2f：自回归序列 TV=%.6f，MLM 一次=%.6f，倍数 %.4f"
          % (d, ar, d, ar / d))

# ----------------------------------------------------------------------
# 3. 一轮坐标重预测把相关性补回来
# ----------------------------------------------------------------------
# 真实分布：AB / BA 各 0.5；初始因子化 q0 在四个状态上均匀
def gibbs_sweep(dist, p_true, shape=2):
    """先更新第一个变量、再更新第二个变量，返回新分布。"""
    table = dist.reshape(shape, shape)
    joint = p_true.reshape(shape, shape)
    # 更新 y1 | y2
    cond1 = joint / joint.sum(axis=0, keepdims=True)
    table = cond1 * table.sum(axis=0, keepdims=True)
    # 更新 y2 | y1
    cond2 = joint / joint.sum(axis=1, keepdims=True)
    table = cond2 * table.sum(axis=1, keepdims=True)
    return table.ravel()


q0 = np.full(4, 0.25)
q1 = gibbs_sweep(q0, p_two)
tv0 = 0.5 * np.abs(q0 - p_two).sum()
tv1 = 0.5 * np.abs(q1 - p_two).sum()
print("\n=== 一轮坐标重预测 ===")
print("初始 TV = %.6f，一轮后 TV = %.3e" % (tv0, tv1))

# ----------------------------------------------------------------------
# 4. 并行度与前向次数
# ----------------------------------------------------------------------
m_slots = 8
print("\n=== 前向次数 ===")
print("自回归解码 m=%d：%d 次前向；MLM：1 次；比值 %.1f" % (m_slots, m_slots, m_slots))
T, mask_ratio = 64, 0.15
print("标准 MLM 每次前向监督 %.1f 个位置，本方案监督 %d 个答案槽位，比值 %.4f"
      % (T * mask_ratio, 16, 16 / (T * mask_ratio)))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

ax = axes[0]
xpos = np.arange(4)
ax.bar(xpos - 0.2, p_two, width=0.4, color="#2b6cb0", label="真实 $p(y|x)$")
ax.bar(xpos + 0.2, q_two, width=0.4, color="#c53030", label="因子化 $q$")
ax.set_xticks(xpos)
ax.set_xticklabels(["AA", "AB", "BA", "BB"])
ax.set_ylabel("概率")
ax.set_title("两条答案：$q$ 在 AA/BB 上各浪费 0.25")
ax.legend(fontsize=8)
ax.grid(alpha=0.25, axis="y")

ax = axes[1]
names = ["唯一答案", "两条答案", "语法 3/9"]
vals = [kl_point, kl_two, kl_gram]
ax.bar([0, 1, 2], vals, color=["#2f855a", "#c53030", "#805ad5"], width=0.55)
for k, v in enumerate(vals):
    ax.text(k, v + 0.02, "%.4f" % v, ha="center", fontsize=8)
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(names)
ax.set_ylabel("$KL(p\\|q)$")
ax.set_title("答案唯一是因子化成立的充要条件")
ax.grid(alpha=0.25, axis="y")

ax = axes[2]
ms = np.arange(1, 21)
for d, color in [(0.02, "#2b6cb0"), (0.05, "#c53030"), (0.10, "#2f855a")]:
    ax.plot(ms, 1.0 - (1.0 - d) ** ms, color=color, lw=2, label="自回归 $\\delta$=%.2f" % d)
    ax.axhline(d, color=color, ls=":", lw=1)
ax.set_xlabel("答案长度 $m$")
ax.set_ylabel("序列 $TV$")
ax.set_title("自回归复合，MLM 停在水平虚线")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_01_mlm_rc.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_01_mlm_rc.png")
