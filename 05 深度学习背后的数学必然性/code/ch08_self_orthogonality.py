# -*- coding: utf-8 -*-
"""
Self-Orthogonality Module：核正交化 = 把 Gram 矩阵的条件数压向 1
（苏剑林《Self-Orthogonality Module：一个即插即用的核正交化模块》 https://spaces.ac.cn/archives/7169）

对 x 在单位球面上均匀采样，两个核向量 w_i,w_j 的夹角为 θ，则
    ϑ_{ij} = E_x[sgn(x^⊤w_i) sgn(x^⊤w_j)] = 1 - 2θ/π.
θ=π/2 时 ϑ=0，这就是"正交"的二值哈希刻画。样本估计
    ϑ_{ij} ≈ (1/b) Σ_α sgn(x_α^⊤w_i) sgn(x_α^⊤w_j)
           = (Y_i/||Y_i||)^⊤(Y_j/||Y_j||),  Y = sgn(X^⊤W),
于是正则项可以直接用当前层输出构造（自正交化）：
    R = λ1 (Σ_{i≠j} ϑ_{ij})² + λ2 Σ_{i≠j} ϑ_{ij}².
λ1 只压平均值，λ2 压所有成对夹角；λ1≫λ2 使约束更柔和。
正交化的收益是 Gram 矩阵 K=W^⊤W 的条件数 κ(K)=κ(W)² 趋近 1，
即各"视角"不冗余、梯度不会被病态方向放大。

本脚本验证：ϑ-θ 恒等式、tanh 光滑近似、SOM 与 BigGAN 型正则的优化效果。

运行：python ch08_self_orthogonality.py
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

rng = np.random.default_rng(7169)
out_dir = os.path.dirname(os.path.abspath(__file__))

d, b = 16, 1000
b_mc = 40000

# ----------------------------------------------------------------------
# 1. ϑ 与夹角 θ 的恒等式
# ----------------------------------------------------------------------
print("=== 局部敏感哈希恒等式 ===")
thetas = np.linspace(0.01, np.pi - 0.01, 25)
emp, theory = [], []
for th in thetas:
    wi = np.zeros(d); wi[0] = 1.0
    wj = np.zeros(d); wj[0] = np.cos(th); wj[1] = np.sin(th)
    X = rng.normal(size=(b_mc, d))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    s1 = np.sign(X @ wi)
    s2 = np.sign(X @ wj)
    emp.append(np.mean(s1 * s2))
    theory.append(1 - 2 * th / np.pi)
emp, theory = np.array(emp), np.array(theory)
print("max|实测 - (1-2θ/π)| = %.5f" % np.max(np.abs(emp - theory)))
print("θ=π/4 时实测 %.5f，理论 %.5f；θ=π/2 时实测 %.5f"
      % (np.interp(np.pi / 4, thetas, emp), 0.5,
         np.interp(np.pi / 2, thetas, emp)))

# ----------------------------------------------------------------------
# 2. 优化：SOM 正则 vs BigGAN 型正交正则
# ----------------------------------------------------------------------
def gram_stats(W):
    K = W.T @ W
    off = K - np.diag(np.diag(K))
    return (np.linalg.cond(K), np.sqrt(np.mean(off ** 2)),
            np.abs(np.linalg.norm(W, axis=0) - 1).mean())


def som_grad(W, X, lam1=100.0, lam2=1.0, gamma=10.0):
    Y = np.tanh(gamma * (X @ W))
    n = np.linalg.norm(Y, axis=0, keepdims=True)
    Z = Y / n
    G = Z.T @ Z
    off = G - np.diag(np.diag(G))
    s = off.sum()
    M = 2 * lam1 * s + 2 * lam2 * off
    M = M - np.diag(np.diag(M))
    GZ = 2 * Z @ M
    GY = GZ / n - Z * (np.sum(Z * GZ, axis=0, keepdims=True) / n)
    return gamma * X.T @ (GY * (1 - Y ** 2))


def biggan_grad(W, lam=1.0):
    K = W.T @ W
    return 4 * lam * W @ (K - np.eye(K.shape[0]))


W0 = rng.normal(size=(d, 8)) / np.sqrt(d)
X = rng.normal(size=(b, d))

hist = {"SOM": [], "BigGAN": [], "masked": []}
W_som, W_big, W_mask = W0.copy(), W0.copy(), W0.copy()
lr = 0.2
for t in range(2000):
    hist["SOM"].append(gram_stats(W_som))
    hist["BigGAN"].append(gram_stats(W_big))
    hist["masked"].append(gram_stats(W_mask))
    g = som_grad(W_som, X, gamma=5.0)
    W_som -= lr * g / (np.linalg.norm(g) + 1e-12)
    # ϑ 对列模长不变，固定为单位长度只优化角度
    W_som /= np.linalg.norm(W_som, axis=0, keepdims=True)
    g = biggan_grad(W_big)
    W_big -= lr * g / (np.linalg.norm(g) + 1e-12)
    K = W_mask.T @ W_mask
    off = K - np.diag(np.diag(K))
    g = 2 * W_mask @ off
    W_mask -= lr * g / (np.linalg.norm(g) + 1e-12)

print("\n=== 三种正则的优化结果（2000 步） ===")
for name in ["SOM", "BigGAN", "masked"]:
    k0, o0, n0 = hist[name][0]
    k1, o1, n1 = hist[name][-1]
    print("%-7s：κ %.3f → %.3f，offdiag RMS %.5f → %.5f，列模长偏差 %.5f → %.5f"
          % (name, k0, k1, o0, o1, n0, n1))

# Gram 条件数与核条件数的平方关系
Wk = rng.normal(size=(d, 8))
print("\n=== 条件数的平方关系 ===")
print("κ(W^T W)=%.6f，κ(W)^2=%.6f"
      % (np.linalg.cond(Wk.T @ Wk), np.linalg.cond(Wk) ** 2))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

ax = axes[0]
ax.plot(thetas, emp, "o", ms=4, color="#2b6cb0", label="Monte Carlo")
ax.plot(thetas, theory, color="#c53030", lw=2, label="$1-2\\theta/\\pi$")
ax.axhline(0, color="gray", ls=":", lw=1)
ax.axvline(np.pi / 2, color="gray", ls=":", lw=1)
ax.set_xlabel("夹角 $\\theta$")
ax.set_ylabel("$\\vartheta_{ij}$")
ax.set_title("正交 $\\Leftrightarrow \\theta=\\pi/2 \\Leftrightarrow \\vartheta=0$")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[1]
for name, c in [("SOM", "#2b6cb0"), ("BigGAN", "#c53030"), ("masked", "#2f855a")]:
    ax.plot([h[0] for h in hist[name]], lw=2, color=c, label=name)
ax.set_xlabel("优化步数")
ax.set_ylabel("Gram 条件数 $\\kappa(W^\\top W)$")
ax.set_title("正交正则把条件数压向 1")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[2]
K_som = W_som.T @ W_som
im = ax.imshow(K_som, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_title("优化后的 Gram 矩阵（SOM）")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_05_08_self_orthogonality.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_05_08_self_orthogonality.png")
