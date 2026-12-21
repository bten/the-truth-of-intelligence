# -*- coding: utf-8 -*-
"""
能量视角 GAN（一）：挖坑 + 跳坑。
U(x) 在每个真样本处挖一个势阱；判别器目标
  min_U E_p[U] - E_q[U] + lambda E_p[||grad U||^2]
把真样本放到极小值（零中心梯度惩罚），生成器让假样本滚到最近的坑。
带动量会越过最近的坑，是 mode collapse 的一个几何来源。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"

modes = np.array([0.0, 2.0])
depth = np.array([0.7, 1.0])   # 近坑较浅、远坑更深
w = 0.55


def U_batch(H):
    """H 形状 (T, n) 或 (n,)，对最后一维逐点求能量。"""
    H = np.asarray(H)
    return -np.sum(depth * np.exp(-(H[..., None] - modes) ** 2 / (2 * w * w)), axis=-1)


def U(x):
    x = np.asarray(x)
    return U_batch(x)


def dU(x):
    e = np.exp(-(x[:, None] - modes[None, :]) ** 2 / (2 * w * w))
    return np.sum(depth * (x[:, None] - modes[None, :]) / (w * w) * e, axis=1)


def run(momentum, x0, steps=500, lr=0.06, beta=0.9):
    x = np.array(x0, dtype=float)
    v = np.zeros_like(x)
    hist = [x.copy()]
    for _ in range(steps):
        if momentum:
            v = beta * v + lr * dU(x)
            x = x - v
        else:
            x = x - lr * dU(x)
        hist.append(x.copy())
    return x, np.array(hist)

x_uniform = np.linspace(-1.0, 3.0, 24)
x_plain, h_plain = run(False, x_uniform)
x_mom, h_mom = run(True, x_uniform)

# 非对称初值：所有粒子都从 -0.5 附近出发，最近的坑是 0，更远处是更深的 2
x_left = -1.5 + 0.01 * np.linspace(-1, 1, 24)
xl_plain, hl_plain = run(False, x_left)
xl_mom, hl_mom = run(True, x_left, steps=600, lr=0.03, beta=0.995)

def assign(x):
    return np.argmin(np.abs(x[:, None] - modes[None, :]), axis=1)

def coverage(x):
    a = assign(x)
    return np.array([np.sum(a == k) for k in range(len(modes))])

# 轨迹穿越势阱边界的次数（以相邻两个模式的中点为界）
bounds = 0.5 * (modes[1:] + modes[:-1])
def crossings(hist):
    s = np.sign(hist[:, :, None] - bounds[None, None, :])
    return int(np.sum(np.abs(np.diff(s, axis=0)) > 0))

cov_plain = coverage(x_plain)
cov_mom = coverage(x_mom)
dist_plain = np.mean(np.abs(x_plain - modes[assign(x_plain)]))
dist_mom = np.mean(np.abs(x_mom - modes[assign(x_mom)]))

# 梯度惩罚：真样本（坑底）与随机点的对比
gp_data = np.mean(dU(modes) ** 2)
x_rand = np.linspace(-2.6, 2.6, 400)
gp_rand = np.mean(dU(x_rand) ** 2)

# hinge：D=4U 时，超过 |D|>1 的区域梯度被截断
D_data = 4 * U(modes)
D_rand = 4 * U(x_rand)
hinge_data_zero = np.mean(np.maximum(0, 1 + D_data) == 0)
hinge_fake_zero = np.mean(np.maximum(0, 1 - D_rand) == 0)

# 能量下降与越过模式
E_plain = np.mean(U(h_plain), axis=1)
E_mom = np.mean(U(h_mom), axis=1)
overshoot = np.max(np.abs(h_mom))

print("=== 挖坑：势阱与梯度惩罚 ===")
print("坑底 |U'| 最大值 = %.3e" % np.max(np.abs(dU(modes))))
print("E_p[|U'|^2] (真样本) = %.3e" % gp_data)
print("随机点 E[|U'|^2] = %.6f" % gp_rand)
print("比值 = %.3e" % (gp_data / gp_rand))
print()
print("=== 跳坑：动量与覆盖 ===")
print("无动量终点覆盖 = %s, 平均距离 = %.6f" % (cov_plain.tolist(), dist_plain))
print("带动量终点覆盖 = %s, 平均距离 = %.6f" % (cov_mom.tolist(), dist_mom))
print("轨迹穿越阱界次数：无动量 %d, 带动量 %d" % (crossings(h_plain), crossings(h_mom)))
print("左端初值覆盖：无动量 %s, 带动量 %s" %
      (coverage(xl_plain).tolist(), coverage(xl_mom).tolist()))
print("左端穿过阱界次数：无动量 %d, 带动量 %d" %
      (crossings(hl_plain), crossings(hl_mom)))
print("左端动量轨迹 x 范围 = [%.6f, %.6f]" % (np.min(hl_mom), np.max(hl_mom)))
print("动量轨迹最大 |x| = %.6f" % np.max(np.abs(h_mom)))
print("能量：无动量 %.6f -> %.6f" % (E_plain[0], E_plain[-1]))
print("能量：带动量 %.6f -> %.6f" % (E_mom[0], E_mom[-1]))
print()
print("=== hinge 的截断 ===")
print("D=4U 时，数据侧 hinge 为 0 的比例 = %.4f" % hinge_data_zero)
print("随机点上假样本侧 hinge 为 0 的比例 = %.4f" % hinge_fake_zero)

# ---------------- 画图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

ax = axes[0]
xs = np.linspace(-3.2, 3.2, 500)
ax.plot(xs, U(xs), "k-", lw=1.8, label=r"$U(x)$")
for m in modes:
    ax.axvline(m, color="gray", ls=":", lw=0.9)
ax.scatter(modes, U(modes), color="k", zorder=5, label="真样本/坑底")
ax.set_xlabel("x"); ax.set_ylabel("U(x)")
ax.set_title("挖坑：真样本在坑底，假样本在坑腰"); ax.legend(); ax.grid(alpha=0.3)

ax = axes[1]
idx = np.arange(len(modes))
ax.bar(idx - 0.18, coverage(xl_plain), width=0.36, label="无动量")
ax.bar(idx + 0.18, coverage(xl_mom), width=0.36, label="带动量")
ax.set_xticks(idx); ax.set_xticklabels([r"$x=%g$" % m for m in modes])
ax.set_ylabel("落到该坑的粒子数")
ax.set_title("同一初值：动量越过最近的坑"); ax.legend(); ax.grid(alpha=0.3, axis="y")

ax = axes[2]
ax.plot(x_rand, dU(x_rand) ** 2, label=r"$U'(x)^2$")
ax.scatter(modes, dU(modes) ** 2, color="k", zorder=5, label="真样本处")
ax.set_yscale("log")
ax.set_xlabel("x"); ax.set_ylabel(r"$U'(x)^2$")
ax.set_title("零中心梯度惩罚在坑底自动为零"); ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_10_energy_gan_hole_jump.png", dpi=150)
print("saved fig_05_10_energy_gan_hole_jump.png")
