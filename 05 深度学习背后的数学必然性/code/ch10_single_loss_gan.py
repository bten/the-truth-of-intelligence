# -*- coding: utf-8 -*-
"""
巧断梯度：用 stop_gradient 把 GAN 的两个目标合成单个 loss。
记 L(D,G) 为判别器目标，则
  L(D,G) - L(D, sg[G])
前向恒为 0，反向对 D 的梯度为 0、对 G 的梯度为 dL/dG。
因此一个 loss + 系数 lambda 就能同时训练 D 与 G，lambda 等价于两者学习率之比。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
rng = np.random.RandomState(17)

M = 800
xp = rng.randn(M)          # 真样本
z = rng.randn(M)           # 噪声
sigmoid = lambda t: 1.0 / (1.0 + np.exp(-t))
softplus = lambda t: np.logaddexp(0.0, t)   # 光滑 hinge


def D(x, w):
    return w * x


def G_of(z, a, b):
    return a * z + b


def L_D_stop(w, g):
    """判别器目标；g 是 stop_gradient 之后的常数数组。"""
    return np.mean(softplus(1.0 + D(xp, w))) + np.mean(softplus(1.0 - D(g, w)))


def L_G_live(w, a, b):
    """前向恒为 0：同一对象减去自己的停梯度副本。"""
    g = G_of(z, a, b)
    return np.mean(D(g, w)) - np.mean(D(g, w))


def grad_D(w, a, b):
    g = G_of(z, a, b)
    return np.mean(xp * sigmoid(1.0 + w * xp)) - np.mean(g * sigmoid(1.0 - w * g))


def grad_G(w):
    return np.array([np.mean(w * z), np.mean(w * np.ones_like(z))])


w0, a0, b0 = 0.35, 0.8, 0.2
lam = 1.0
g_stop = G_of(z, a0, b0)     # 前向值；反向时视为常数

# ---------- 1. 前向恒等式 ----------
lD = L_D_stop(w0, g_stop)
lG = L_G_live(w0, a0, b0)

# ---------- 2. 梯度分离：解析 vs 中心差分 ----------
eps = 1e-6
fd_w = (L_D_stop(w0 + eps, g_stop) - L_D_stop(w0 - eps, g_stop)) / (2 * eps)
fd_a = (L_D_stop(w0, g_stop) + lam * np.mean(w0 * G_of(z, a0 + eps, b0))
        - lam * np.mean(w0 * g_stop)) / (2 * eps) \
       - (L_D_stop(w0, g_stop) + lam * np.mean(w0 * G_of(z, a0 - eps, b0))
          - lam * np.mean(w0 * g_stop)) / (2 * eps)
fd_b = (L_D_stop(w0, g_stop) + lam * np.mean(w0 * G_of(z, a0, b0 + eps))
        - lam * np.mean(w0 * g_stop)) / (2 * eps) \
       - (L_D_stop(w0, g_stop) + lam * np.mean(w0 * G_of(z, a0, b0 - eps))
          - lam * np.mean(w0 * g_stop)) / (2 * eps)
an_w = grad_D(w0, a0, b0)
an_a, an_b = grad_G(w0)
sep_err = max(abs(fd_w - an_w), abs(fd_a - an_a), abs(fd_b - an_b))

# 合成 loss 的梯度 = (grad_D, lambda*grad_G)
comb_err = max(abs(fd_w - an_w), abs(fd_a - lam * an_a), abs(fd_b - lam * an_b))

# ---------- 3. lambda 即学习率比 ----------
g_norm = np.hypot(an_a, an_b)
ratios = {}
for lam_i in (0.25, 0.5, 1.0, 2.0):
    ratios[lam_i] = lam_i * g_norm / abs(an_w)

# ---------- 4. 单 loss 与 1:1 交替训练的轨迹 ----------
def train(mode, steps=60, lr=0.05, lam=1.0):
    w, a, b = w0, a0, b0
    hist = []
    for _ in range(steps):
        if mode == "single":
            gw = grad_D(w, a, b)
            ga, gb = lam * grad_G(w)
            w -= lr * gw; a -= lr * ga; b -= lr * gb
        else:
            # 先更新 D 一步，再用新的 w 更新 G 一步
            gw = grad_D(w, a, b)
            w -= lr * gw
            ga, gb = grad_G(w)
            a -= lr * ga; b -= lr * gb
        hist.append([w, a, b])
    return np.array(hist)

h_single = train("single")
h_alt = train("alternate")
param_dev_1 = np.max(np.abs(h_single[0] - h_alt[0]))
param_dev_60 = np.max(np.abs(h_single[-1] - h_alt[-1]))

print("=== 单一 loss 的前向值 ===")
print("L_D = %.12f" % lD)
print("L_G = %.3e（前向恒为 0）" % abs(lG))
print("L_comb 前向 = %.12f" % (lD + lam * lG))
print()
print("=== 梯度分离 ===")
print("grad_D = %.9f" % an_w)
print("grad_G = (%.9f, %.9f)" % (an_a, an_b))
print("解析 vs 差分最大偏差 = %.3e" % sep_err)
print("合成 loss 梯度与 (grad_D, lambda*grad_G) 最大偏差 = %.3e" % comb_err)
print()
print("=== lambda 作为学习率比 ===")
for k, v in ratios.items():
    print("lambda=%.2f  ||Delta G||/||Delta D|| = %.6f" % (k, v))
print()
print("=== 单 loss 与交替训练 ===")
print("一步后参数最大偏差 = %.3e" % param_dev_1)
print("60 步后参数最大偏差 = %.3e" % param_dev_60)
print("单 loss 终点 (w,a,b) = (%.6f, %.6f, %.6f)" % tuple(h_single[-1]))
print("交替终点 (w,a,b) = (%.6f, %.6f, %.6f)" % tuple(h_alt[-1]))

# ---------------- 画图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

ax = axes[0]
lams = np.array([0.25, 0.5, 1.0, 2.0])
ax.plot(lams, [ratios[k] for k in lams], "o-")
ax.plot(lams, lams, "--", label=r"$y=\lambda$")
ax.set_xlabel(r"$\lambda$"); ax.set_ylabel(r"$\|\nabla_G\|/\|\nabla_D\|$")
ax.set_title(r"$\lambda$ 就是生成器/判别器学习率比"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(h_single[:, 0], label=r"$w$ (单 loss)")
ax.plot(h_alt[:, 0], "--", label=r"$w$ (交替)")
ax.plot(h_single[:, 1], label=r"$a$ (单 loss)")
ax.plot(h_alt[:, 1], "--", label=r"$a$ (交替)")
ax.set_xlabel("step"); ax.set_ylabel("参数")
ax.set_title("单 loss 与 1:1 交替的轨迹"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[2]
ax.bar(["L_comb", "L_D", "L_G"], [lD + lam * lG, lD, abs(lG)])
ax.set_ylabel("loss 值")
ax.set_title("打印的 loss 只看到判别器目标"); ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig("fig_05_10_single_loss_gan.png", dpi=150)
print("saved fig_05_10_single_loss_gan.png")
