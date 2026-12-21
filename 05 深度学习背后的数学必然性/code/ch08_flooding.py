# -*- coding: utf-8 -*-
"""Flooding：为什么训练损失不必降到零，以及"损失地板"从哪来。

把损失改成
    L~(theta) = |L(theta) - b| + b.
当 L>b 时梯度就是 grad L；当 L<b 时梯度变成 -grad L（把损失往回推）。
于是 L<b 的区域是排斥的，参数只能在 L=b 的水平集附近来回振荡：
    d(L-b)/dt = -eta * |grad L|^2 * sign(L-b).
训练损失因此有一个由 b 给定的硬地板，而不是软惩罚。

本脚本在带噪多项式回归上对比：
  1) 普通 GD 把训练 MSE 压到 0，测试 MSE 反而变大；
  2) Flooding 把训练 MSE 钉在 b，测试 MSE 随 b 呈 U 形；
  3) 地板附近的振荡幅度随学习率 eta 增大（噪声注入尺度 ~ eta*|grad L|）。

运行：python ch08_flooding.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import logging
from numpy.polynomial.legendre import legvander

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(7643)
deg = 13

x = np.linspace(-1, 1, 14)
y = np.sin(2 * np.pi * x) + 0.3 * rng.normal(size=x.size)
xte = np.linspace(-1, 1, 300)
yte = np.sin(2 * np.pi * xte)
Phi = legvander(x, deg)
Pte = legvander(xte, deg)
scales = np.linalg.norm(Phi, axis=0)
scales[scales == 0] = 1.0
Phi = Phi / scales
Pte = Pte / scales


def loss_and_grad(w, Phi, y):
    r = Phi @ w - y
    return np.mean(r ** 2), 2 * Phi.T @ r / len(y)


def train(b, eta=0.01, steps=20000, w0=None):
    w = np.zeros(deg + 1) if w0 is None else w0.copy()
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    tr, te = [], []
    for t in range(1, steps + 1):
        L, g = loss_and_grad(w, Phi, y)
        tr.append(L)
        te.append(np.mean((Pte @ w - yte) ** 2))
        if b is not None:
            g = g * np.sign(L - b)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g ** 2
        mhat = m / (1 - 0.9 ** t)
        vhat = v / (1 - 0.999 ** t)
        w -= eta * mhat / (np.sqrt(vhat) + 1e-8)
    return w, np.array(tr), np.array(te)


# ---------------- 普通 GD ----------------
w_gd, tr_gd, te_gd = train(None)
print("[普通GD] 末段训练 MSE=%.4f，测试 MSE=%.4f"
      % (tr_gd[-1000:].mean(), te_gd[-1000:].mean()))

# ---------------- Flooding 扫描 ----------------
bs = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
rows = []
for b in bs:
    w, tr, te = train(b)
    rows.append((b, tr[-1000:].mean(), te[-1000:].mean(), tr[-2000:].std()))
    print("[Flooding] b=%.3f：训练 MSE 末段=%.4f（目标 %.3f），"
          "测试 MSE=%.4f，末段振荡 std=%.5f"
          % (b, tr[-1000:].mean(), b, te[-1000:].mean(), tr[-2000:].std()))

rows = np.array(rows)
i_best = np.argmin(rows[:, 2])
print("[最优] b=%.3f 时测试 MSE 最小=%.4f；普通 GD 为 %.4f，降低 %.1f%%"
      % (rows[i_best, 0], rows[i_best, 2], te_gd[-1000:].mean(),
         100 * (1 - rows[i_best, 2] / te_gd[-1000:].mean())))

# ---------------- 振荡幅度 vs 学习率 ----------------
print("[振荡] b=0.02 时不同学习率的末段 std：")
etas = [0.005, 0.01, 0.02, 0.04]
stds = []
for eta in etas:
    _, tr, _ = train(0.02, eta=eta, steps=30000)
    s = tr[-2000:].std()
    stds.append(s)
    print("  eta=%.3f：std=%.5f" % (eta, s))

# ---------------- 1D 二次型的显式地板 ----------------
a, c, bq = 2.0, 0.0, 0.02
th = 3.0
traj = []
for _ in range(4000):
    L = 0.5 * a * (th - 1.0) ** 2 + c
    traj.append(L)
    th -= 0.01 * a * (th - 1.0) * np.sign(L - bq)
traj = np.array(traj)
print("[二次型] L=0.5*2*(theta-1)^2，b=0.02：末段损失均值=%.5f，"
      "std=%.5f，下穿 b 的比例=%.4f"
      % (traj[-1000:].mean(), traj[-1000:].std(), np.mean(traj[-1000:] < bq)))

# ---------------- 作图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

ax = axes[0]
ax.plot(x, y, "ko", ms=5, label="train (noisy)")
ax.plot(xte, yte, "k--", lw=1, label="true signal")
ax.plot(xte, Pte @ w_gd, color="tab:red", label="GD: train$\\to$0")
ax.plot(xte, Pte @ train(0.02)[0], color="tab:blue", label="flooding $b=0.02$")
ax.set_title("(a) zero training loss vs loss floor")
ax.legend(fontsize=7); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(rows[:, 0], rows[:, 2], "o-", label="test MSE")
ax.axhline(te_gd[-1000:].mean(), color="tab:red", ls="--", label="GD test MSE")
ax.set_xscale("log"); ax.set_xlabel("flood level $b$"); ax.set_ylabel("test MSE")
ax.set_title("(b) test error is U-shaped in $b$")
ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")

ax = axes[2]
ax.plot(etas, stds, "s-")
ax.set_xlabel("learning rate $\\eta$"); ax.set_ylabel("std of train loss near floor")
ax.set_title("(c) chattering amplitude grows with $\\eta$")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_05_08_flooding.png", dpi=150, bbox_inches="tight")
plt.close()
print("图片已保存: fig_05_08_flooding.png")
