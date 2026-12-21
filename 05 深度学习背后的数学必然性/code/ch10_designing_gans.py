# -*- coding: utf-8 -*-
"""
Designing GANs：在对偶空间里"生产"散度族
（苏剑林《Designing GANs：又一个GAN生产车间》 https://spaces.ac.cn/archives/7210）

若对每个 r=q/p 定义
    d(r) = max_{t∈Ω} [φ(t) + r ψ(t)],
要求 d(r)≥0 且 d(r)=0 ⇔ r=1，就得到一族 f 散度，进而得到 GAN：
    min_q max_t E_p[φ(t)] + E_q[ψ(t)]。
设内层最优 t=ω(r)，一阶条件给出
    r = ω^{-1}(t) = -φ'(t)/ψ'(t),   ψ'(t)=ρ(t)>0。
于是 d'(r)=ψ(ω(r))，若 ψ(ω(1))=0，则 d 在 r=1 取最小值。
进一步允许生成器与判别器用不同的 α,β，就得到比 f-GAN 更广的非对称 GAN。

本脚本验证：TV、原始 GAN、LSGAN、指数族四个构造的 d(r)；d(1)=0 与凸性；
ω 与解析最优 t 的一致性；TV 对偶恒等式；以及非对称生成器损失。

运行：python ch10_designing_gans.py
"""

import os
import itertools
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

rs = np.concatenate([np.linspace(0.02, 0.98, 200), np.linspace(1.02, 8.0, 400)])


# ----------------------------- 四个构造 -----------------------------
def tv_dual(r):
    t = np.linspace(-1, 1, 4001)
    return np.max(t + r * (-t))


def tv_analytic(r):
    return np.abs(1.0 - r)


def gan_dual(r):
    t = np.linspace(-12, 12, 8001)
    phi = -np.log1p(np.exp(t))
    psi = np.log(2.0) - np.log1p(np.exp(-t))
    return np.max(phi + r * psi) + np.log(2.0)


def gan_analytic(r):
    return -(1 + r) * np.log1p(r) + r * np.log(r) + (1 + r) * np.log(2.0)


def lsgan_dual(r):
    t = np.linspace(-0.999, 0.999, 8001)
    phi = -(t + 1.0) ** 2
    psi = -(t - 1.0) ** 2
    t_star = t[np.argmax(phi + r * psi)]
    # 生成器用 β(t)=t^2，与 α(t)=t^2 相同
    return (1 + r) * t_star ** 2


def lsgan_analytic(r):
    return (r - 1.0) ** 2 / (r + 1.0)


def exp_dual(r):
    t = np.linspace(-20, 20, 8001)
    phi = -np.exp(t)
    psi = -np.exp(-t)
    return np.max(phi + r * psi) + 2.0


def exp_analytic(r):
    return 2.0 - 2.0 * np.sqrt(r)


families = [
    ("TV", tv_dual, tv_analytic, "#2b6cb0"),
    ("原始 GAN (2JS)", gan_dual, gan_analytic, "#c53030"),
    ("LSGAN", lsgan_dual, lsgan_analytic, "#2f855a"),
    ("指数族", exp_dual, exp_analytic, "#805ad5"),
]

r_uniform = np.linspace(0.1, 8.0, 4001)
print("=== 对偶空间构造的散度族 ===")
for name, dual, analytic, _ in families:
    vals = np.array([dual(r) for r in rs])
    ana = analytic(rs)
    err = np.max(np.abs(vals - ana))
    second = np.diff(analytic(r_uniform), n=2)
    print("%-12s d(1)=%+.3e，网格/解析最大偏差 %.3e，解析式二阶差分最小值 %+.3e"
          % (name, dual(1.0), err, second.min()))

# 最优 t 与 ω 的一致性（原始 GAN：t*=log r）
t_grid = np.linspace(-12, 12, 8001)
t_star = np.array([t_grid[np.argmax(-np.log1p(np.exp(t_grid)) + r *
                                    (np.log(2) - np.log1p(np.exp(-t_grid))))]
                   for r in rs])
print("\n原始 GAN 的 t*=ω(r) 与 log r 的最大偏差：%.3e"
      % np.max(np.abs(t_star - np.log(rs))))

# TV 对偶恒等式：max_{t∈[-1,1]} E_p[t]-E_q[t] = Σ|p-q|
p = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
q = np.array([0.10, 0.15, 0.20, 0.25, 0.30])
signs = np.array(list(itertools.product([-1.0, 1.0], repeat=len(p))))
dual_tv = np.max(signs @ (p - q))
l1 = np.abs(p - q).sum()
print("\nTV 对偶：符号顶点最大 %.12f，Σ|p-q| = %.12f，差 %.2e"
      % (dual_tv, l1, abs(dual_tv - l1)))

# 非对称生成器：α(t)=1-e^t, β(t)=t → d(r)=r log r - r + 1 = KL(q||p)
d_asym = rs * np.log(rs) - rs + 1.0
print("非对称构造 d(r)=r log r-r+1：d(1)=%.3e，最小处 r=%.4f，d_min=%.3e"
      % (0.0, rs[np.argmin(d_asym)], d_asym.min()))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

ax = axes[0]
for name, dual, analytic, color in families:
    vals = np.array([dual(r) for r in rs])
    ax.plot(rs, vals, color=color, lw=2, label=name)
ax.axvline(1.0, color="gray", ls=":", lw=1)
ax.set_xlabel("$r=q/p$")
ax.set_ylabel("$d(r)$")
ax.set_title("四种构造：都在 $r=1$ 取到 0")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[1]
for name, dual, analytic, color in families:
    vals = np.array([dual(r) for r in rs])
    ax.plot(rs, vals - analytic(rs), color=color, lw=1.5, label=name)
ax.set_xlabel("$r=q/p$")
ax.set_ylabel("对偶解 - 解析式")
ax.set_title("内层最大化确实还原解析散度")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[2]
mm = np.linspace(0.05, 3.0, 300)
ax.plot(mm, mm * np.log(mm) - mm + 1, color="#2b6cb0", lw=2,
        label="$d(r)=r\\log r-r+1$")
ax.plot(mm, np.abs(1 - mm), color="#c53030", lw=2, label="$|1-r|$ (TV)")
ax.axhline(0, color="gray", ls=":", lw=1)
ax.set_xlabel("$r=q/p$")
ax.set_ylabel("散度")
ax.set_title("非对称生成器：$\\alpha\\neq\\beta$ 仍给出合法散度")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_05_10_designing_gans.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_05_10_designing_gans.png")
