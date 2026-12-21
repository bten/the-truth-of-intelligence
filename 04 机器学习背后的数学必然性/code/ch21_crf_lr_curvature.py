# -*- coding: utf-8 -*-
"""
CRF 层的学习率为什么必须更大：对数配分函数的曲率
（苏剑林《你的CRF层的学习率可能不够大》 https://spaces.ac.cn/archives/7196）

CRF 的负对数似然是
    -log P(y|x) = log Z(x) - s(y|x),
其中 log Z 是 log-sum-exp，因而
    ∇_θ log Z = E_p[φ],   ∇²_θ log Z = Cov_p(φ),
φ 是特征计数（发射分数与转移计数）。也就是说，CRF 损失的曲率不是常数，
而是**后验方差**：模型越自信，曲率越小，梯度也越小。

对单个二分类因子 p=σ(Δ)，有
    ∂(-log p)/∂Δ = p - 1,   ∂²(-log p)/∂Δ² = p(1-p)。
当发射分数已经把 p 推到 0.9975（Δ=6）时，梯度只剩 Δ=0 时的 0.5%，
要让转移参数获得同样的更新，学习率必须放大约 1/(1-p) 倍——这正是
"CRF 层要用 100~1000 倍学习率"的算术来源。

本脚本验证：局部因子的梯度/曲率、精确 CRF 的 Hessian = 特征计数协方差、
以及固定发射分数时转移参数在不同学习率下的更新步数。

运行：python ch21_crf_lr_curvature.py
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


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ----------------------------------------------------------------------
# 1. 单个二分类因子：梯度与曲率随置信度衰减
# ----------------------------------------------------------------------
print("=== 局部因子的梯度与曲率（y=1） ===")
for gap in [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]:
    p = sigmoid(gap)
    grad = p - 1.0
    curv = p * (1 - p)
    mult = 0.5 / (1 - p)
    print("Δ=%4.1f：p=%.9f，梯度=%+.3e，曲率=%.3e，等更新学习率倍数=%.1f"
          % (gap, p, grad, curv, mult))

# ----------------------------------------------------------------------
# 2. 精确 CRF：Hessian = 特征计数协方差
# ----------------------------------------------------------------------
n, K = 3, 2
f = np.array([[0.2, -0.3], [0.4, -0.1], [0.8, -0.6]])
S = np.array([[0.1, 0.5], [0.3, -0.2]])
paths = list(itertools.product(range(K), repeat=n))


def path_score(y):
    s = f[0, y[0]]
    cnt = np.zeros((K, K))
    for k in range(1, n):
        s += S[y[k - 1], y[k]] + f[k, y[k]]
        cnt[y[k - 1], y[k]] += 1
    return s, cnt


scores = np.array([path_score(y)[0] for y in paths])
counts = np.array([path_score(y)[1].ravel() for y in paths])
m = scores.max()
w = np.exp(scores - m)
w /= w.sum()
mean_cnt = w @ counts
cov_cnt = (counts - mean_cnt).T @ ((counts - mean_cnt) * w[:, None])


def logZ(Smat):
    sc = []
    for y in paths:
        s = f[0, y[0]]
        for k in range(1, n):
            s += Smat[y[k - 1], y[k]] + f[k, y[k]]
        sc.append(s)
    sc = np.array(sc)
    mm = sc.max()
    return mm + np.log(np.exp(sc - mm).sum())


h = 1e-5
hess = np.zeros((K * K, K * K))
# 逐列数值二阶导
for a in range(K * K):
    for b in range(K * K):
        Spp = S.copy(); Spm = S.copy(); Smp = S.copy(); Smm = S.copy()
        Spp.flat[a] += h; Spp.flat[b] += h
        Spm.flat[a] += h; Spm.flat[b] -= h
        Smp.flat[a] -= h; Smp.flat[b] += h
        Smm.flat[a] -= h; Smm.flat[b] -= h
        hess[a, b] = (logZ(Spp) - logZ(Spm) - logZ(Smp) + logZ(Smm)) / (4 * h * h)

print("\n=== 精确 CRF：Hessian 与协方差 ===")
print("max|Hessian - Cov(计数)| = %.3e" % np.max(np.abs(hess - cov_cnt)))
print("协方差最小特征值 = %.3e（半正定）" % np.min(np.linalg.eigvalsh(cov_cnt)))

# ----------------------------------------------------------------------
# 3. 转移参数的学习步数：固定发射分数 a=6
# ----------------------------------------------------------------------
a = 6.0
steps = 20000
print("\n=== 固定发射分数 a=6 时，转移参数的 20000 步更新 ===")
traj = {}
for eta in [1e-5, 1e-2, 1.0]:
    b = 0.0
    hist = []
    for t in range(steps):
        b += eta * (1.0 - sigmoid(a + b))
        if t % 200 == 0:
            hist.append(b)
    traj[eta] = hist
    print("学习率 %.0e：20000 步后 b=%.6f，等价的梯度放大倍数 %.0f"
          % (eta, b, eta / 1e-5))
T_analytic = (np.exp(a + 1.0) - np.exp(a)) / 1e-5
print("解析估计：把 b 从 0 推到 1，lr=1e-5 需要 %.3e 步；lr=1e-2 少 1000 倍"
      % T_analytic)

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

ax = axes[0]
gaps = np.linspace(-6, 10, 400)
ps = sigmoid(gaps)
ax.plot(gaps, np.abs(ps - 1), color="#2b6cb0", lw=2, label="$|p-1|$（梯度）")
ax.plot(gaps, ps * (1 - ps), color="#c53030", lw=2, label="$p(1-p)$（曲率）")
ax.set_yscale("log")
ax.set_xlabel("发射分数差 $\\Delta$")
ax.set_ylabel("量级")
ax.set_title("置信度越高，CRF 梯度与曲率越小")
ax.legend(fontsize=8)
ax.grid(alpha=0.25, which="both")

ax = axes[1]
ax.plot(traj[1e-5], color="#2b6cb0", lw=2, label="$\\eta=10^{-5}$")
ax.plot(traj[1e-2], color="#c53030", lw=2, label="$\\eta=10^{-2}$（1000×）")
ax.plot(traj[1.0], color="#2f855a", lw=2, label="$\\eta=1$（100000×）")
ax.set_xlabel("训练步数（×200）")
ax.set_ylabel("转移分数 $b$")
ax.set_title("小学习率下转移矩阵几乎不动")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[2]
im = ax.imshow(cov_cnt, cmap="Blues")
ax.set_title("$\\nabla^2\\log Z=$ 转移计数的协方差")
ax.set_xticks(range(K * K))
ax.set_yticks(range(K * K))
ax.set_xticklabels(["00", "01", "10", "11"], fontsize=8)
ax.set_yticklabels(["00", "01", "10", "11"], fontsize=8)
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_04_21_crf_lr_curvature.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_04_21_crf_lr_curvature.png")
