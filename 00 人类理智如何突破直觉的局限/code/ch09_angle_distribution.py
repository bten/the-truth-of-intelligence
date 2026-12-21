# -*- coding: utf-8 -*-
"""
n 维空间下两个随机向量的夹角分布
（苏剑林《n维空间下两个随机向量的夹角分布》 https://spaces.ac.cn/archives/7076）

固定 y=(1,0,...,0)，把单位向量 x 写成 n 维超球坐标，x_1=cos(phi_1)，
故夹角 theta=phi_1。超球面微元中 phi_1 的因子是 sin^{n-2}(phi_1)，于是

    p_n(theta) = Gamma(n/2) / (Gamma((n-1)/2) sqrt(pi)) * sin^{n-2}(theta),

换元 eta=cos(theta) 得

    p_n(eta) ∝ (1-eta^2)^{(n-3)/2}，
    eta^2 ~ Beta(1/2, (n-1)/2),   E[eta^2]=1/n,  E[eta^4]=3/(n(n+2)).

在 theta=pi/2 附近展开 log sin^{n-2}，得 theta 近似 N(pi/2, 1/(n-2))。
本脚本核验密度、Beta 律、方差表与尾部概率。
运行：python ch09_angle_distribution.py

注：本文件放在 00 卷第 9 章目录下，故沿用 ch09_ 前缀。
"""

import os
from math import gamma, lgamma, pi, sqrt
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

rng = np.random.default_rng(7076)
out_dir = os.path.dirname(os.path.abspath(__file__))


def density_theta(theta, n):
    logc = lgamma(n / 2.0) - lgamma((n - 1) / 2.0) - 0.5 * np.log(pi)
    return np.exp(logc + (n - 2) * np.log(np.sin(theta)))


def beta_pdf(x, a=0.5, b=None):
    b = b if b is not None else 0.5
    logc = lgamma(a + b) - lgamma(a) - lgamma(b)
    return np.exp(logc + (a - 1) * np.log(x) + (b - 1) * np.log1p(-x))


def cosine_samples(n, m):
    """分块采样，避免高维时一次性占用过大内存。"""
    chunk = max(1, int(2_000_000 // n))
    out = []
    left = m
    while left > 0:
        k = min(chunk, left)
        x = rng.normal(size=(k, n))
        y = rng.normal(size=(k, n))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        y /= np.linalg.norm(y, axis=1, keepdims=True)
        out.append(np.sum(x * y, axis=1))
        left -= k
    return np.concatenate(out)


def exact_moments(n, grid):
    p = density_theta(grid, n)
    p /= np.trapezoid(p, grid)
    mean = np.trapezoid(grid * p, grid)
    var = np.trapezoid((grid - mean) ** 2 * p, grid)
    return mean, var


print("=== 密度核验（直方图 vs 解析式） ===")
grid = np.linspace(1e-6, pi - 1e-6, 40001)
sample_sizes = {3: 100000, 10: 100000, 100: 40000}
cos_dict = {}
for n in [3, 10, 100]:
    cos = cosine_samples(n, sample_sizes[n])
    cos_dict[n] = cos
    theta = np.arccos(np.clip(cos, -1, 1))
    hist, edges = np.histogram(theta, bins=120, range=(0, pi), density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    an = density_theta(centers, n)
    tv = 0.5 * np.sum(np.abs(hist - an)) * (pi / 120)
    print("n=%3d：密度 TV 距离 = %.6f，直方图峰值 %.6f，解析峰值 %.6f"
          % (n, tv, hist.max(), density_theta(np.array([pi / 2]), n)[0]))

print("\n=== 方差：实测 / 解析积分 / 1/(n-2) ===")
sample_more = {1000: 8000, 4096: 2000}
for n in [3, 10, 100, 1000, 4096]:
    m = sample_sizes.get(n, sample_more.get(n))
    cos = cos_dict.get(n)
    if cos is None:
        cos = cosine_samples(n, m)
    theta = np.arccos(np.clip(cos, -1, 1))
    emp_var = np.var(theta)
    _, ex_var = exact_moments(n, grid)
    print("n=%4d：实测方差 %.6f，解析积分 %.6f，1/(n-2) %.6f"
          % (n, emp_var, ex_var, 1.0 / (n - 2)))

print("\n=== cos 的矩与 Beta 律 ===")
for n in [3, 10, 100]:
    eta = cos_dict[n]
    print("n=%3d：E[cos^2] 实测 %.6f 理论 %.6f；E[cos^4] 实测 %.6f 理论 %.6f"
          % (n, np.mean(eta ** 2), 1.0 / n,
             np.mean(eta ** 4), 3.0 / (n * (n + 2))))

n = 10
eta2 = cos_dict[n] ** 2
hist, edges = np.histogram(eta2, bins=80, range=(0, 1), density=True)
centers = 0.5 * (edges[:-1] + edges[1:])
bp = beta_pdf(centers, 0.5, (n - 1) / 2.0)
beta_tv = 0.5 * np.sum(np.abs(hist - bp)) / 80
print("n=10：cos^2 的直方图与 Beta(1/2, (n-1)/2) 的 TV 距离 = %.6f" % beta_tv)

print("\n=== 二维均匀角 / 三维均匀 cos ===")
cos2 = cosine_samples(2, 80000)
theta2 = np.arccos(np.clip(cos2, -1, 1))
h2, e2 = np.histogram(theta2, bins=80, range=(0, pi), density=True)
tv2 = 0.5 * np.sum(np.abs(h2 - 1.0 / pi)) * (pi / 80)
n3 = 3
cos3 = cos_dict[n3]
h3, e3 = np.histogram(cos3, bins=80, range=(-1, 1), density=True)
tv3 = 0.5 * np.sum(np.abs(h3 - 0.5)) * (2.0 / 80)
print("n=2：theta 与均匀分布的 TV 距离 = %.6f" % tv2)
print("n=3：cos(theta) 与均匀分布的 TV 距离 = %.6f" % tv3)

print("\n=== 尾部概率 P(|cos theta| > 0.1)（解析） ===")


def tail_prob(n, x0=0.01):
    xx = np.linspace(x0, 1 - 1e-12, 200001)
    return np.trapezoid(beta_pdf(xx, 0.5, (n - 1) / 2.0), xx)


for n in [100, 1000, 4096]:
    print("n=%4d：%.6e" % (n, tail_prob(n)))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

ax = axes[0]
th = np.linspace(1e-6, pi - 1e-6, 2000)
for n, color in zip([3, 10, 100], ["#4C72B0", "#DD8452", "#55A868"]):
    ax.hist(np.arccos(np.clip(cos_dict[n], -1, 1)), bins=100, range=(0, pi),
            density=True, histtype="step", lw=1.2, alpha=0.55, color=color)
    ax.plot(th, density_theta(th, n), lw=2.2, color=color, label=f"n={n}")
ax.set_xlabel(r"夹角 $\theta$（弧度）")
ax.set_ylabel("概率密度")
ax.set_title(r"$p_n(\theta)\propto\sin^{n-2}\theta$")
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
ns = np.array([3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 4096])
vars_exact = np.array([exact_moments(int(n), grid)[1] for n in ns])
ax.loglog(ns, vars_exact, "o-", label="解析积分", color="#C44E52")
ax.loglog(ns, 1.0 / (ns - 2), "--", label=r"$1/(n-2)$", color="#8172B3")
ax.set_xlabel("维度 n")
ax.set_ylabel(r"$\mathrm{Var}(\theta)$")
ax.set_title("方差按 $1/(n-2)$ 衰减")
ax.legend()
ax.grid(alpha=0.3, which="both")

ax = axes[2]
NB = 10
x = np.linspace(1e-6, 1 - 1e-6, 400)
ax.plot(x, beta_pdf(x, 0.5, (NB - 1) / 2.0), lw=2.2, color="#C44E52",
        label=r"Beta$(1/2,(n-1)/2)$")
ax.hist(eta2, bins=80, range=(0, 1), density=True, histtype="step",
        lw=1.4, color="#4C72B0", label=r"$\cos^2\theta$ 样本")
ax.set_xlabel(r"$\cos^2\theta$")
ax.set_ylabel("概率密度（对数）")
ax.set_yscale("log")
ax.set_xlim(0, 0.5)
ax.set_ylim(1e-2, 1e3)
ax.set_title("n=10：夹角余弦平方服从 Beta 分布")
ax.legend()
ax.grid(alpha=0.3, which="both")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_00_09_angle_distribution.png"), dpi=150)
print("\n图已保存：fig_00_09_angle_distribution.png")
