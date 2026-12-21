# -*- coding: utf-8 -*-
"""
GLANN / IMLE：生成分布是狄拉克混合 q(x)=E_z delta(x-G(z))。
用方差 sigma^2 的高斯光滑 delta，最大似然化为
  L = -log E_z exp(-||x-G(z)||^2/(2 sigma^2))，
sigma->0 时 logsumexp 退化为 min，得到最近邻损失。
GLO 先把每个真样本学成一个隐编码，再在隐空间做 IMLE。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
rng = np.random.RandomState(5)

# ---------- 数据与固定的生成器 ----------
M = 600
X = np.concatenate([rng.randn(M // 2) * 0.45 - 1.6, rng.randn(M // 2) * 0.45 + 1.6])
N = 41
Z = np.linspace(-3, 3, N)
G = 2.4 * np.tanh(1.3 * Z)          # 一维“生成器”，把先验铺到 [-2.4, 2.4]
D2 = (X[:, None] - G[None, :]) ** 2  # M x N 距离平方

# ---------- 1. soft-min 收敛到硬 min ----------
sigmas = np.array([0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
def softmin_d2(D2, s):
    a = -D2 / (2 * s * s)
    m = np.max(a, axis=1, keepdims=True)
    logmean = m[:, 0] + np.log(np.mean(np.exp(a - m), axis=1))
    return -2 * s * s * logmean
soft = np.array([np.mean(softmin_d2(D2, s)) for s in sigmas])
hard = np.mean(np.min(D2, axis=1))
gap = np.abs(soft - hard) / hard

# ---------- 2. 最近邻覆盖 ----------
nn = np.argmin(D2, axis=1)
nn_dist = np.sqrt(np.min(D2, axis=1))
cover = np.mean(nn_dist < 0.3)
used = len(np.unique(nn))

# ---------- 3. GLO：为每个真样本学一个隐编码 ----------
d = 2
W = rng.randn(2, d)
b = rng.randn(2)
# 只保留一个标量输出
W1 = W[0:1, :]
b1 = b[0:1]
def gen(z):
    return 2.4 * np.tanh(z @ W1.T + b1)[:, 0]

zcode = rng.randn(M, d)
z_init = zcode.copy()
lr = 0.15
before = np.mean(np.abs(X - gen(z_init)))
for _ in range(400):
    pred = gen(zcode)
    r = pred - X
    # d/dz of 2.4*tanh(zW^T+b): 2.4*(1-tanh^2)*W
    u = zcode @ W1.T + b1
    grad = (r[:, None] * 2.4 * (1 - np.tanh(u) ** 2) * W1)
    zcode -= lr * grad
after = np.mean(np.abs(X - gen(zcode)))
glo_gain = 1 - after / before

# 隐空间 IMLE：从先验采样，到学到的编码的最近邻距离
Zp = rng.randn(M, d)
lat_d2 = np.sum((zcode[:, None, :] - Zp[None, :, :]) ** 2, axis=2)
lat_nn = np.sqrt(np.min(lat_d2, axis=1))
lat_cover = np.mean(lat_nn < 0.8)

print("=== soft-min -> hard min ===")
print("hard min 均值 = %.6f" % hard)
for s, sm, g in zip(sigmas, soft, gap):
    print("sigma=%.3f  soft=%.6f  gap=%.3e" % (s, sm, g))
print()
print("=== 最近邻覆盖 ===")
print("平均最近邻距离 = %.6f, 最大 = %.6f" % (nn_dist.mean(), nn_dist.max()))
print("距离<0.3 的比例 = %.4f, 被使用的假样本数 = %d/%d" % (cover, used, N))
print()
print("=== GLO ===")
print("GLO 前平均绝对误差 = %.6f, 后 = %.6f, 降幅 = %.2f%%" %
      (before, after, 100 * glo_gain))
print("隐空间平均最近邻距离 = %.6f" % lat_nn.mean())

# ---------------- 画图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

ax = axes[0]
ax.semilogy(sigmas, gap + 1e-300, "o-")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%.0e" % v))
ax.set_xlabel(r"光滑尺度 $\sigma$"); ax.set_ylabel("相对 gap")
ax.set_title(r"soft-min 随 $\sigma\to0$ 收敛到硬 min"); ax.grid(alpha=0.3)

ax = axes[1]
ax.scatter(X[::6], np.zeros_like(X[::6]), s=12, alpha=0.5, label="真样本")
ax.scatter(G, np.ones(N) * 0.5, s=24, marker="|", label="假样本 G(z)")
for i in range(0, M, 40):
    ax.plot([X[i], G[nn[i]]], [0, 0.5], color="gray", lw=0.5, alpha=0.5)
ax.set_yticks([0, 0.5]); ax.set_yticklabels(["真", "假"])
ax.set_title("最近邻指派"); ax.legend(loc="upper right"); ax.grid(alpha=0.2)

ax = axes[2]
ax.hist(np.abs(X - gen(zcode)), bins=40, alpha=0.6, label="GLO 后")
ax.hist(np.abs(X - gen(z_init)), bins=40, alpha=0.6, label="GLO 前")
ax.set_xlabel(r"$|x-G(z)|$"); ax.set_ylabel("频数")
ax.set_title("GLO 把隐编码拉到样本附近"); ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_10_glann.png", dpi=150)
print("saved fig_05_10_glann.png")
