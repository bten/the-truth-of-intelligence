# -*- coding: utf-8 -*-
"""
对抗训练 = 最坏扰动下的鲁棒优化
（苏剑林《对抗训练浅谈：意义、方法和思考》 https://spaces.ac.cn/archives/7234）

对抗训练求解
    min_θ E max_{||δ||_p ≤ ε} L(x+δ, y; θ)。

一阶展开后，内层最大化只依赖梯度的对偶范数：
    max_{||δ||_p≤ε} <g, δ> = ε ||g||_q,  1/p + 1/q = 1。
于是 L∞ 球的最优扰动是 ε·sign(g)（对偶 L1），L2 球的是 ε·g/||g||。

把 δ 代回参数梯度，可得
    ∇_θ L(x+δ) ≈ ∇_θ [ L(x) + (ε/2)||∇_x L||² ]   (δ = εg)
    ∇_θ L(x+δ) ≈ ∇_θ [ L(x) + ε||∇_x L|| ]        (δ = εg/||g||),
即对抗训练在最坏方向上一阶等价于梯度惩罚，也就是局部 Lipschitz 约束。
本脚本验证对偶范数、FGSM 的一阶最优性、梯度惩罚等价性与范数选择的影响。

运行：python ch08_adversarial_fgm.py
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

rng = np.random.default_rng(7234)
out_dir = os.path.dirname(os.path.abspath(__file__))

d_in, H, d_out = 8, 16, 1
W1 = rng.normal(size=(H, d_in)) / np.sqrt(d_in)
b1 = rng.normal(size=H) * 0.1
W2 = rng.normal(size=(d_out, H)) / np.sqrt(H)
b2 = np.zeros(d_out)

x0 = rng.normal(size=d_in)
y0 = np.array([0.7])


def f(x):
    return W2 @ np.tanh(W1 @ x + b1) + b2


def loss(x, y=y0):
    r = f(x) - y
    return 0.5 * float(r @ r)


def grad_x(x, y=y0):
    t = np.tanh(W1 @ x + b1)
    J = W2 @ (np.diag(1 - t ** 2) @ W1)   # 1 x d_in
    return J.T @ (f(x) - y)


def grad_W2(x, y=y0):
    t = np.tanh(W1 @ x + b1)
    return np.outer(f(x) - y, t)


eps = 0.2
g = grad_x(x0)
g_norm = np.linalg.norm(g)

# ----------------------------------------------------------------------
# 1. 对偶范数：L∞ 球与 L2 球的最坏一阶增量
# ----------------------------------------------------------------------
# L∞：在 2^d 个顶点上枚举（d=8，可精确枚举）
corners = np.array(np.meshgrid(*[[-1, 1]] * d_in)).reshape(d_in, -1).T
lin_vals = corners @ g
max_lin_linf = eps * np.max(np.abs(lin_vals))
dual_linf = eps * np.linalg.norm(g, ord=1)
max_lin_l2 = eps * g_norm
dual_l2 = eps * np.linalg.norm(g, ord=2)
print("=== 对偶范数与最坏扰动 ===")
print("L∞ 球：枚举最大 <g,δ> = %.8f，eps*||g||_1 = %.8f，差 %.2e"
      % (max_lin_linf, dual_linf, abs(max_lin_linf - dual_linf)))
print("L2 球：解析最大 <g,δ> = %.8f，eps*||g||_2 = %.8f"
      % (max_lin_l2, dual_l2))
print("||g||_1/||g||_2 = %.4f（维度 d=%d 时约为 sqrt(2d/pi)=%.4f）"
      % (np.linalg.norm(g, 1) / g_norm, d_in,
         np.sqrt(2 * d_in / np.pi)))

# ----------------------------------------------------------------------
# 2. 实际损失增量：FGSM 方向 vs L2 方向
# ----------------------------------------------------------------------
delta_inf = eps * np.sign(g)
delta_l2 = eps * g / g_norm
inc_inf = loss(x0 + delta_inf) - loss(x0)
inc_l2 = loss(x0 + delta_l2) - loss(x0)
print("\n=== 一阶最优性与实际增量 ===")
print("L∞ FGSM：预测 %.6f，实测 %.6f，比值 %.4f"
      % (dual_linf, inc_inf, inc_inf / dual_linf))
print("L2 归一化：预测 %.6f，实测 %.6f，比值 %.4f"
      % (dual_l2, inc_l2, inc_l2 / dual_l2))
print("L∞ 增量 / L2 增量 = %.4f" % (inc_inf / inc_l2))

# ----------------------------------------------------------------------
# 3. 梯度惩罚等价性：参数梯度的一阶展开
# ----------------------------------------------------------------------
def param_grad_at(x):
    """返回 (dL/dW1, dL/db1, dL/dW2, dL/db2) 的展平向量。"""
    t = np.tanh(W1 @ x + b1)
    r = f(x) - y0
    gW2 = np.outer(r, t)
    gt = (W2.T @ r) * (1 - t ** 2)
    gW1 = np.outer(gt, x)
    gb1 = gt
    gb2 = r
    return np.concatenate([gW1.ravel(), gb1.ravel(), gW2.ravel(), gb2.ravel()])


def penalty_grad(x, kind):
    """数值差分计算 ∇_θ penalty，penalty 只通过 g(x;θ) 依赖 θ。"""
    base = param_grad_at(x)
    out = np.zeros_like(base)
    h = 1e-6
    params = [W1, b1, W2, b2]
    vec = np.concatenate([p.ravel() for p in params])
    for i in range(vec.size):
        old = vec[i]
        vec[i] = old + h
        # 写回
        k = 0
        for p in params:
            p[...] = vec[k:k + p.size].reshape(p.shape)
            k += p.size
        gp = grad_x(x)
        pen_plus = 0.5 * gp @ gp if kind == "sq" else np.linalg.norm(gp)
        vec[i] = old - h
        k = 0
        for p in params:
            p[...] = vec[k:k + p.size].reshape(p.shape)
            k += p.size
        gm = grad_x(x)
        pen_minus = 0.5 * gm @ gm if kind == "sq" else np.linalg.norm(gm)
        vec[i] = old
        k = 0
        for p in params:
            p[...] = vec[k:k + p.size].reshape(p.shape)
            k += p.size
        out[i] = (pen_plus - pen_minus) / (2 * h)
    return base, out


print("\n=== 对抗训练 ↔ 梯度惩罚（参数梯度） ===")
for eps_test in [0.01, 0.05, 0.1]:
    # δ = ε g：对抗梯度
    gW1_adv = None
    # 用差分算 L(x+δ) 对 θ 的梯度
    def total_grad(x):
        return param_grad_at(x)
    # 数值差分整个对抗损失
    h = 1e-6
    params = [W1, b1, W2, b2]
    vec = np.concatenate([p.ravel() for p in params])
    adv_grad = np.zeros_like(vec)
    for i in range(vec.size):
        old = vec[i]
        vals = []
        for sgn in [1, -1]:
            vec[i] = old + sgn * h
            k = 0
            for p in params:
                p[...] = vec[k:k + p.size].reshape(p.shape)
                k += p.size
            gg = grad_x(x0)
            xx = x0 + eps_test * gg
            vals.append(loss(xx))
        vec[i] = old
        k = 0
        for p in params:
            p[...] = vec[k:k + p.size].reshape(p.shape)
            k += p.size
        adv_grad[i] = (vals[0] - vals[1]) / (2 * h)
    base, pen = penalty_grad(x0, "sq")
    approx = base + 0.5 * eps_test * pen
    rel = np.linalg.norm(adv_grad - approx) / np.linalg.norm(adv_grad)
    cos = adv_grad @ approx / (np.linalg.norm(adv_grad) * np.linalg.norm(approx))
    print("eps=%.2f：||adv - (base+eps/2*pen)||/||adv|| = %.2e，余弦 = %.6f"
          % (eps_test, rel, cos))

# ----------------------------------------------------------------------
# 4. 梯度惩罚确实压低梯度范数
# ----------------------------------------------------------------------
eta = 0.01
norm_hist = []
for step in range(40):
    gg = grad_x(x0)
    norm_hist.append(np.linalg.norm(gg))
    # 只更新 W2 做演示
    W2 -= eta * (grad_W2(x0) + eps * grad_W2(x0 + eps * gg))
norm_hist.append(np.linalg.norm(grad_x(x0)))
print("\n=== 梯度惩罚的动态效果 ===")
print("||∇_x L|| 初始 %.6f，40 步后 %.6f，下降 %.2f%%"
      % (norm_hist[0], norm_hist[-1], 100 * (1 - norm_hist[-1] / norm_hist[0])))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

ax = axes[0]
ts = np.linspace(-1, 1, 50)
base_loss = loss(x0)
ax.plot(ts, [loss(x0 + t * delta_inf) - base_loss for t in ts],
        color="#2b6cb0", lw=2, label="沿 FGSM 方向 $\\epsilon\\,\\mathrm{sign}(g)$")
ax.plot(ts, [loss(x0 + t * delta_l2) - base_loss for t in ts],
        color="#c53030", lw=2, label="沿 L2 方向 $\\epsilon g/\\|g\\|$")
ax.axvline(1.0, color="gray", ls=":", lw=1)
ax.set_xlabel("扰动缩放 $t$（$\\delta=t\\delta^*$）")
ax.set_ylabel("损失增量")
ax.set_title("两种约束下的最坏方向")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[1]
ds = np.arange(2, 129, 2)
ratios = []
for dd in ds:
    gg = rng.normal(size=dd)
    ratios.append(np.linalg.norm(gg, 1) / np.linalg.norm(gg, 2))
ax.plot(ds, ratios, "o", ms=3, color="#2b6cb0", label="随机梯度实测")
ax.plot(ds, np.sqrt(2 * ds / np.pi), color="#c53030", lw=2,
        label="$\\sqrt{2d/\\pi}$")
ax.set_xlabel("维度 $d$")
ax.set_ylabel("$\\|g\\|_1/\\|g\\|_2$")
ax.set_title("L∞ 扰动的一阶增益随维度增长")
ax.legend(fontsize=9)
ax.grid(alpha=0.25)

ax = axes[2]
ax.plot(norm_hist, color="#2f855a", lw=2)
ax.set_xlabel("梯度惩罚步数")
ax.set_ylabel("$\\|\\nabla_x L\\|_2$")
ax.set_title("对抗训练把局部 Lipschitz 常数压低")
ax.grid(alpha=0.25)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_05_08_adversarial_fgm.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_05_08_adversarial_fgm.png")
