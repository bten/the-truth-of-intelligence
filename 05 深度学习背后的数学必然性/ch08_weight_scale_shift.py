# -*- coding: utf-8 -*-
"""L2 正则为什么会被"权重尺度偏移"骗掉。

对正齐次激活（ReLU 及其光滑近似），把每一层做
    W_l -> gamma_l W_l,  b_l -> gamma_l b_l,
输出整体乘 prod_l gamma_l。取 prod_l gamma_l=1，网络函数完全不变，
但 L2 正则 sum_l ||W_l||^2 会变。于是优化器可以在不改变模型的前提下
把 L2 降下去——L2 确实"起作用"了，泛化却没有提升。

本脚本验证：
  1) 规范变换下输出逐点不变（浮点误差级）；
  2) L2 在规范轨道上有唯一最小值 L*(prod a_l)^{1/L}，且各层范数相等；
  3) L2 梯度与规范方向不正交，log||W_l|| 的梯度与规范方向严格正交；
  4) 任务梯度按 1/gamma 与 gamma 反向缩放，乘积不变（有效学习率被改写）。

运行：python ch08_weight_scale_shift.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(7681)

d_in, H, d_out = 3, 6, 2
W1 = rng.normal(0, 1.0, size=(H, d_in))
b1 = rng.normal(0, 0.3, size=H)
W2 = rng.normal(0, 0.5, size=(d_out, H))
b2 = rng.normal(0, 0.1, size=d_out)
x = rng.normal(size=d_in)
t = rng.normal(size=d_out)


def forward(W1, b1, W2, b2):
    h = np.maximum(W1 @ x + b1, 0.0)
    return W2 @ h + b2, h


y0, h0 = forward(W1, b1, W2, b2)
a1 = np.sum(W1 ** 2) + np.sum(b1 ** 2)
a2 = np.sum(W2 ** 2)
print("[初始] ||W1,b1||^2=%.6f，||W2||^2=%.6f，L2=%.6f" % (a1, a2, a1 + a2))

# ---------------- 1) 规范变换：输出不变 ----------------
gammas = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
outs, l2s = [], []
for g in gammas:
    y, _ = forward(g * W1, g * b1, W2 / g, b2)
    outs.append(np.abs(y - y0).max())
    l2s.append(g ** 2 * a1 + a2 / g ** 2)
print("[不变性] gamma=0.25/0.5/1/2/4 时输出最大偏差=%.3e/%.3e/%.3e/%.3e/%.3e"
      % tuple(outs))
print("[L2] 同一轨道上 L2=%.4f/%.4f/%.4f/%.4f/%.4f"
      % tuple(l2s))

# 理论最优 gamma 与最小 L2
g_star = (a2 / a1) ** 0.25
l2_min = 2 * np.sqrt(a1 * a2)
print("[最优] gamma*=%.6f，L2_min=%.6f，比初始下降 %.2f%%"
      % (g_star, l2_min, 100 * (1 - l2_min / (a1 + a2))))
print("[最优] 此时两层的范数平方=%.6f（应相等）"
      % (g_star ** 2 * a1))

# ---------------- 2) 规范方向上的梯度投影 ----------------
# 规范方向 v = d/dgamma (gamma W1, gamma b1, W2/gamma) at gamma=1
vW1, vb1, vW2 = W1.copy(), b1.copy(), -W2.copy()
# L2 的梯度
gW1_l2, gb1_l2, gW2_l2 = 2 * W1, 2 * b1, 2 * W2
ip_l2 = np.sum(gW1_l2 * vW1) + np.sum(gb1_l2 * vb1) + np.sum(gW2_l2 * vW2)
# WEISSI: log||W_l|| 的梯度 W_l/||W_l||^2
gW1_w = W1 / a1
gb1_w = b1 / a1
gW2_w = W2 / a2
ip_w = np.sum(gW1_w * vW1) + np.sum(gb1_w * vb1) + np.sum(gW2_w * vW2)
print("[正交性] <grad L2, v>=%.6f（不为零）" % ip_l2)
print("[正交性] <grad sum log||W||, v>=%.3e（机器精度）" % ip_w)

# ---------------- 3) 任务梯度随规范变换的缩放 ----------------
def task_grads(W1, b1, W2, b2):
    y, h = forward(W1, b1, W2, b2)
    dy = y - t
    gW2 = np.outer(dy, h)
    gb2 = dy.copy()
    dh = (W2.T @ dy) * (h > 0)
    gW1 = np.outer(dh, x)
    gb1 = dh.copy()
    return gW1, gb1, gW2, gb2


g1_0, gb1_0, g2_0, gb2_0 = task_grads(W1, b1, W2, b2)
n1_0 = np.sqrt(np.sum(g1_0 ** 2) + np.sum(gb1_0 ** 2))
n2_0 = np.sqrt(np.sum(g2_0 ** 2))
print("[任务梯度] 初始 ||g1||=%.6f，||g2||=%.6f，乘积=%.6f"
      % (n1_0, n2_0, n1_0 * n2_0))
for g in [0.5, 1.0, 2.0]:
    g1, gb1, g2, gb2 = task_grads(g * W1, g * b1, W2 / g, b2)
    n1 = np.sqrt(np.sum(g1 ** 2) + np.sum(gb1 ** 2))
    n2 = np.sqrt(np.sum(g2 ** 2))
    print("[任务梯度] gamma=%.1f：||g1||/||g1_0||=%.4f（理论 %.4f），"
          "||g2||/||g2_0||=%.4f（理论 %.4f），乘积比=%.6f"
          % (g, n1 / n1_0, 1.0 / g, n2 / n2_0, g, n1 * n2 / (n1_0 * n2_0)))

# ---------------- 作图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
gs = np.logspace(-2, 2, 300)

ax = axes[0]
ax.plot(gs, gs ** 2 * a1 + a2 / gs ** 2, lw=2)
ax.axvline(g_star, color="tab:red", ls="--", label=r"$\gamma^*=%.3f$" % g_star)
ax.axhline(l2_min, color="k", ls=":", lw=1, label=r"$L2_{\min}=%.2f$" % l2_min)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$\gamma$"); ax.set_ylabel("L2")
ax.set_title("(a) L2 has a minimum along the gauge orbit")
ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")

ax = axes[1]
ax.plot(gs, [np.abs(forward(g * W1, g * b1, W2 / g, b2)[0] - y0).max()
             for g in gs], lw=2)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$\gamma$"); ax.set_ylabel("max |output change|")
ax.set_title("(b) the function is exactly invariant")
ax.grid(alpha=0.3, which="both")

ax = axes[2]
ax.bar([r"L2", r"$\sum\log\|W_l\|$"], [ip_l2, ip_w],
       color=["tab:red", "tab:green"])
ax.axhline(0, color="k", lw=1)
ax.set_ylabel(r"$\langle \nabla R, v\rangle$")
ax.set_title("(c) only the log regularizer is gauge-orthogonal")
for i, v in enumerate([ip_l2, ip_w]):
    ax.text(i, v + (0.02 if v >= 0 else -0.02), "%.3e" % v,
            ha="center", fontsize=9)
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_05_08_weight_scale.png", dpi=150, bbox_inches="tight")
plt.close()
print("图片已保存: fig_05_08_weight_scale.png")
