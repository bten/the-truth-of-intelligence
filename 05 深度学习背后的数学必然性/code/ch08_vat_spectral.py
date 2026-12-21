# -*- coding: utf-8 -*-
"""
从随机噪声、梯度惩罚到虚拟对抗训练（VAT）——二阶展开与主特征向量
（苏剑林《泛化性乱弹：从随机噪声、梯度惩罚到虚拟对抗训练》 https://spaces.ac.cn/archives/7466）

给输入加噪声 ε~N(0,σ²I)，对损失做二阶展开并积分：

    E_ε[l(f(x+ε),y)] ≈ l(f(x),y) + (σ²/2) Δ_x l(f(x),y),

但含二阶导不可算。于是把目标换成"模型自身平滑"的
    l(f(x+ε), f(x)) + l(f(x), y)，
由三角/Jensen 不等式它是原目标的上界，且第一项**不需要标签**。

再做一次展开（注意 l(F,F)=0 且对 F 的一阶导在 F=f 处为 0）：

    E_ε l(f(x+ε),f(x)) ≈ (σ²/2) Σ_i ||∇_x f_i(x)||²
                        = (σ²/2) tr(J^T J)。

若不去积分，而是找让 l(f(x+ε),f(x)) 最大的方向，就得到 VAT：

    max_{||u||=1} (ε²/2) u^T H u,   H = J^T J = ∇²_x l(f(x), f_ng(x)),

最优 u 是 H 的主特征向量，用幂迭代 + 差分
    H u ≈ ∇_x l(f(x+ξu), f_ng(x)) / ξ
即可，无需显式 Hessian。本脚本验证这条链：一阶项为 0、H 的谱、
幂迭代、对抗增益、高斯平滑恒等式，以及"标签项在 f=y 处没有方向"。

运行：python ch08_vat_spectral.py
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

rng = np.random.default_rng(7466)
out_dir = os.path.dirname(os.path.abspath(__file__))

d_in, d_out, H = 2, 2, 8
W1 = rng.normal(size=(H, d_in)) * 1.3
b1 = rng.normal(size=H) * 0.3
W2 = rng.normal(size=(d_out, H)) * np.array([[1.6], [0.35]])
b2 = rng.normal(size=d_out)

x0 = np.array([0.6, -0.4])


def f(x):
    return W2 @ np.tanh(W1 @ x + b1) + b2


def f_batch(X):
    """X: (n, d_in) -> (n, d_out)"""
    return np.tanh(X @ W1.T + b1) @ W2.T + b2


def jac(x):
    t = np.tanh(W1 @ x + b1)
    return W2 @ (np.diag(1 - t ** 2) @ W1)


def loss_to_fixed(F, F0):
    """l(F, F0) = 1/2 ||F - F0||^2：F0 视为常数（f_ng）"""
    return 0.5 * np.sum((F - F0) ** 2)


def grad_x_loss(x, F0):
    """∇_x l(f(x), F0)，F0 不求导"""
    return jac(x).T @ (f(x) - F0)


F0 = f(x0)                     # 固定参考输出（相当于 f_ng(x)）
J = jac(x0)
Hm = J.T @ J
lam, V = np.linalg.eigh(Hm)
lam_max, lam_min = lam[-1], lam[0]
u_true = V[:, -1]

print("=== 虚拟对抗训练的二阶结构（f: R^2 -> R^2）===")
print("H = J^T J 的特征值：λ_max=%.6f, λ_min=%.6f, tr=%.6f, 条件数=%.2f"
      % (lam_max, lam_min, np.trace(Hm), lam_max / lam_min))

# 一阶项：d/dε l(f(x+εu), f(x)) 在 ε=0 处为 0
uu = rng.normal(size=d_in); uu /= np.linalg.norm(uu)
eps_fd = 1e-6
slope = (loss_to_fixed(f(x0 + eps_fd * uu), F0) - loss_to_fixed(f(x0), F0)) / eps_fd
print("一阶斜率 d l/dε|_0 = %.3e（应为 0）" % slope)

# 幂迭代（精确 Hu）
u = rng.normal(size=d_in); u /= np.linalg.norm(u)
lam_est = []
for _ in range(20):
    u = Hm @ u
    lam_est.append(u @ Hm @ u / (u @ u))
    u /= np.linalg.norm(u)
lam_est = np.array(lam_est)
print("幂迭代（精确 Hu）20 步：λ 相对误差 %.2e，方向余弦 %.6f"
      % (abs(lam_est[-1] - lam_max) / lam_max, abs(u @ u_true)))

# 幂迭代（差分 Hu）
u2 = rng.normal(size=d_in); u2 /= np.linalg.norm(u2)
xi = 1e-4
for _ in range(20):
    u2 = grad_x_loss(x0 + xi * u2, F0) / xi
    u2 /= np.linalg.norm(u2)
ray = u2 @ Hm @ u2
print("幂迭代（差分 Hu, ξ=1e-4）：Rayleigh 商 %.6f，相对误差 %.2e，方向余弦 %.6f"
      % (ray, abs(ray - lam_max) / lam_max, abs(u2 @ u_true)))

# 对抗增益：最优方向 vs 随机方向
eps_vat = 0.3
obj_adv = 0.5 * eps_vat ** 2 * lam_max
obj_rand = 0.5 * eps_vat ** 2 * np.trace(Hm) / d_in
print("VAT 目标：最优方向 %.6f，随机方向平均 %.6f，增益 %.4f"
      % (obj_adv, obj_rand, obj_adv / obj_rand))

# 高斯平滑恒等式（σ -> 0 时成立）
n_mc = 400000
errs = []
for sigma in [0.02, 0.05, 0.1, 0.2]:
    Z = rng.normal(size=(n_mc, d_in)) * sigma
    vals = 0.5 * np.sum((f_batch(x0 + Z) - F0) ** 2, axis=1)
    theory = 0.5 * sigma ** 2 * np.trace(Hm)
    errs.append(abs(vals.mean() - theory) / theory)
print("高斯噪声 MC / (σ²/2)tr(H) 的相对误差（σ=0.02/0.05/0.1/0.2）："
      + " / ".join("%.2e" % e for e in errs))

# 监督对抗（FGM）在 f(x)=y 处没有方向
y = f(x0)
g_fgm = jac(x0).T @ (f(x0) - y)
print("FGM 在 f(x)=y 处的梯度范数 %.3e（标签项无方向）" % np.linalg.norm(g_fgm))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

ax = axes[0]
th = np.linspace(0, 2 * np.pi, 400)
U = np.stack([np.cos(th), np.sin(th)])
quad = np.einsum("in,ij,jn->n", U, Hm, U)
ax.plot(th, quad, color="#2b6cb0", lw=2, label="$u^\\top H u$")
ax.axhline(lam_max, color="#c53030", ls="--", lw=1.2, label="$\\lambda_{max}$")
ax.axhline(np.trace(Hm) / d_in, color="#2f855a", ls=":", lw=1.2, label="$tr(H)/d$")
ax.set_xlabel("方向角"); ax.set_ylabel("二次型")
ax.set_title("H 的各向异性：主方向与平均方向的差距")
ax.legend(fontsize=8); ax.grid(alpha=0.25)

ax = axes[1]
ax.bar(["$\\lambda_{max}$", "$\\lambda_{min}$"], [lam_max, lam_min], color=["#c53030", "#2b6cb0"], alpha=0.85)
ax.set_ylabel("特征值")
ax.set_title("$H=J^\\top J$：谱是 $J$ 奇异值的平方")
ax.grid(alpha=0.25, axis="y")

ax = axes[2]
sg = np.linspace(0.01, 0.2, 10)
emp = []
for s in sg:
    Zs = rng.normal(size=(40000, d_in)) * s
    vals = 0.5 * np.sum((f_batch(x0 + Zs) - F0) ** 2, axis=1)
    emp.append(vals.mean())
emp = np.array(emp)
ax.plot(sg, emp, "o", ms=4, color="#2b6cb0", label="MC 均值")
ax.plot(sg, 0.5 * sg ** 2 * np.trace(Hm), color="#c53030", lw=2, label="$(σ^2/2)tr(H)$")
ax.set_xlabel("噪声标准差 $σ$"); ax.set_ylabel("平均损失增量")
ax.set_title("小噪声下加噪 = 隐式梯度惩罚")
ax.legend(fontsize=9); ax.grid(alpha=0.25)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_05_08_vat_spectral.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("图已保存：fig_05_08_vat_spectral.png")
