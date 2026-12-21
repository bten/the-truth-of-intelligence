# -*- coding: utf-8 -*-
"""
JoSE：球面约束下的词向量与切空间梯度
（苏剑林《JoSE：球面上的词向量和句向量》 https://spaces.ac.cn/archives/7063）

把词向量约束在单位球面 ||x||=1 上，等价于对 f(x/||x||) 做无约束优化。
令 x=theta/||theta||，链式法则给出

    grad_theta f(theta/||theta||) = (1/||theta||) (I - x x^T) grad_x f(x).

(I-xx^T) 是到切空间的正交投影：它把梯度中"只改变模长"的径向分量删掉，
归一化则是把切向位移重新落回球面的 retraction。JoSE 另加一个阻尼因子

    kappa = 1 + x^T grad f / ||grad f|| = 1 - cos(grad f, -x)，

方向越对齐、步长越小。本脚本核验投影、retraction 与这个因子的代价。
运行：python ch03_jose_spherical.py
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

rng = np.random.default_rng(7063)
out_dir = os.path.dirname(os.path.abspath(__file__))
DIM = 64

# 目标方向 t 与它的正交补方向 e
t = rng.normal(size=DIM)
t /= np.linalg.norm(t)
e = rng.normal(size=DIM)
e -= e.dot(t) * t
e /= np.linalg.norm(e)


def start_at(deg):
    phi = np.deg2rad(deg)
    return np.cos(phi) * t + np.sin(phi) * e


def f(x):
    return -x.dot(t)


def grad_f(x):
    return -t


def normalize(v):
    return v / np.linalg.norm(v)


def tangent_grad(x):
    g = grad_f(x)
    return g - x.dot(g) * x


def step(x, eta, mode):
    g = tangent_grad(x)
    if mode == "projected":
        return normalize(x - eta * g)
    if mode == "jose":
        kappa = 1.0 + x.dot(grad_f(x)) / np.linalg.norm(grad_f(x))
        return normalize(x - eta * kappa * g)
    # 只做欧氏梯度 + 归一化，不投影
    return normalize(x - eta * grad_f(x))


def run(deg, eta=0.1, mode="projected", max_steps=20000, tol=1e-3):
    x = start_at(deg)
    cos_trace = [x.dot(t)]
    for k in range(1, max_steps + 1):
        x = step(x, eta, mode)
        cos_trace.append(x.dot(t))
        if x.dot(t) > 1 - tol:
            return k, np.array(cos_trace)
    return max_steps, np.array(cos_trace)


print("=== 切空间投影 ===")
for deg in [30, 60, 90, 120, 150]:
    x = start_at(deg)
    g = tangent_grad(x)
    print("phi0=%3d°：|g^T x| = %.3e，||g|| = %.6f，sin(phi0) = %.6f，比值 %.6f"
          % (deg, abs(g.dot(x)), np.linalg.norm(g),
             np.sin(np.deg2rad(deg)), np.linalg.norm(g) / np.sin(np.deg2rad(deg))))

print("\n=== 归一化保持模长 ===")
x = start_at(60)
dev = []
for _ in range(1000):
    x = step(x, 0.1, "projected")
    dev.append(abs(np.linalg.norm(x) - 1))
print("1000 步后 max| ||x||-1 | = %.3e，末步 %.3e" % (max(dev), dev[-1]))

print("\n=== 投影 vs 直接欧氏梯度+归一化：只差 O(eta^2) ===")
for eta in [0.01, 0.05, 0.1, 0.2]:
    x = start_at(60)
    a = step(x, eta, "projected")
    b = step(x, eta, "euclidean")
    d = 1.0 - a.dot(b)
    print("eta=%.2f：1-cos(x_proj, x_euclid) = %.3e" % (eta, d))

print("\n=== 收敛到 cos>0.999 所需步数 ===")
rows = []
for deg in [30, 60, 90, 120, 150]:
    kp, _ = run(deg, mode="projected")
    kj, _ = run(deg, mode="jose")
    rows.append((deg, kp, kj))
    print("phi0=%3d°：投影梯度 %5d 步，JoSE 阻尼 %5d 步" % (deg, kp, kj))

print("\n=== 阻尼因子 kappa = 1-cos(phi) ===")
for deg in [30, 90, 150]:
    print("phi=%3d°：kappa = %.6f" % (deg, 1 - np.cos(np.deg2rad(deg))))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

ax = axes[0]
for deg, color in [(30, "#4C72B0"), (120, "#C44E52")]:
    _, cp = run(deg, mode="projected")
    _, cj = run(deg, mode="jose")
    ax.semilogx(np.arange(len(cp)), 1 - cp, color=color, lw=2,
                label=f"投影梯度 phi0={deg}°")
    ax.semilogx(np.arange(len(cj)), 1 - cj, "--", color=color, lw=2,
                label=f"JoSE 阻尼 phi0={deg}°")
ax.set_xlabel("步数")
ax.set_ylabel(r"$1-\cos(x,t)$")
ax.set_title("阻尼因子把近对齐收敛从指数变成代数")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = axes[1]
phis = np.linspace(0, np.pi, 400)
ax.plot(np.rad2deg(phis), np.sin(phis), label=r"$\|g\|=\sin\phi$", color="#4C72B0")
ax.plot(np.rad2deg(phis), np.sin(phis) * (1 - np.cos(phis)),
        label=r"JoSE 步长 $\sin\phi\,(1-\cos\phi)$", color="#C44E52")
ax.plot(np.rad2deg(phis), 1 - np.cos(phis), "--",
        label=r"$\kappa=1-\cos\phi$", color="#55A868")
ax.set_xlabel("初始夹角 phi（度）")
ax.set_title("切向步长与阻尼因子")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
degs = [r[0] for r in rows]
kp = [r[1] for r in rows]
kj = [r[2] for r in rows]
idx = np.arange(len(degs))
ax.bar(idx - 0.2, kp, width=0.4, label="投影梯度", color="#4C72B0")
ax.bar(idx + 0.2, kj, width=0.4, label="JoSE 阻尼", color="#C44E52")
ax.set_yscale("log")
ax.set_xticks(idx)
ax.set_xticklabels([f"{d}°" for d in degs])
ax.set_ylabel("收敛步数")
ax.set_title("阻尼对已对齐方向收得更慢")
ax.legend()
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_03_jose_spherical.png"), dpi=150)
print("\n图已保存：fig_07_03_jose_spherical.png")
