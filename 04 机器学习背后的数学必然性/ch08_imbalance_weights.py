# -*- coding: utf-8 -*-
"""类别不平衡：调权重、移阈值、改 logits 为什么是同一件事。

二分类、p=sigma(z)，先验 pi1=0.1、pi0=0.9。
  - 加权交叉熵的梯度是 w_y (p-y) grad z；
  - 对 logit 加偏置 b 的梯度是 (p-y) grad z；
  - 二者在总体最优处等价，当且仅当 b = log(w1/w0)。
取 w1/w0=pi0/pi1=9，就有 b=log 9，等价于把未加权模型的阈值
从 0.5 移到 pi1=0.1——权重在 log 之后调，logit adjustment 在 log 之前调。

本脚本用 2D 高斯数据核对：
  1) 未加权 / 加权 / 阈值移动 三种做法的召回率、平衡准确率；
  2) 加权解与"未加权 + 阈值 pi1"的预测概率逐点一致；
  3) 光滑准确率的梯度因子 p(1-p) 在 p 很小时把梯度压扁，交叉熵不会；
  4) 光滑 F1 恰好给出正类权重 1-F1/2、负类权重 F1/2。

运行：python ch08_imbalance_weights.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import logging

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["mathtext.rm"] = "DejaVu Sans"
plt.rcParams["mathtext.it"] = "DejaVu Sans:italic"
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(7708)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# ---------------- 数据 ----------------
n0, n1 = 7200, 800
X0 = rng.normal([0.0, 0.0], 1.0, size=(n0, 2))
X1 = rng.normal([2.2, 0.0], 1.0, size=(n1, 2))
X = np.vstack([X0, X1])
y = np.r_[np.zeros(n0), np.ones(n1)]
Xte0 = rng.normal([0.0, 0.0], 1.0, size=(9000, 2))
Xte1 = rng.normal([2.2, 0.0], 1.0, size=(1000, 2))
Xte = np.vstack([Xte0, Xte1])
yte = np.r_[np.zeros(9000), np.ones(1000)]
pi1 = n1 / (n0 + n1)
pi0 = 1.0 - pi1


def fit_logreg(X, y, w_pos=1.0, w_neg=1.0, steps=6000, lr=0.5, l2=1e-3):
    """全批量梯度下降；w_y 只乘在对应样本的损失上。"""
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    wts = np.where(y > 0.5, w_pos, w_neg)
    for _ in range(steps):
        p = sigmoid(X @ w + b)
        g = wts * (p - y)
        gw = X.T @ g / n + l2 * w
        gb = g.mean()
        w -= lr * gw
        b -= lr * gb
    return w, b


w_u, b_u = fit_logreg(X, y)
w_w, b_w = fit_logreg(X, y, w_pos=pi0 / pi1, w_neg=1.0)


def metrics(score, thr=0.5):
    pred = (score > thr).astype(float)
    rec0 = np.mean(pred[yte == 0] == 0)
    rec1 = np.mean(pred[yte == 1] == 1)
    acc = np.mean(pred == yte)
    return acc, rec0, rec1, 0.5 * (rec0 + rec1)


# 三种做法
p_u = sigmoid(Xte @ w_u + b_u)
p_w = sigmoid(Xte @ w_w + b_w)
acc_u, r0_u, r1_u, bal_u = metrics(p_u, 0.5)
acc_t, r0_t, r1_t, bal_t = metrics(p_u, pi1)
acc_w, r0_w, r1_w, bal_w = metrics(p_w, 0.5)
print("[先验] pi1=%.4f，pi0/pi1=%.4f，log(pi0/pi1)=%.6f"
      % (pi1, pi0 / pi1, np.log(pi0 / pi1)))
print("[未加权] acc=%.4f，recall0=%.4f，recall1=%.4f，balanced=%.4f"
      % (acc_u, r0_u, r1_u, bal_u))
print("[阈值移动] thr=pi1=%.3f：acc=%.4f，recall0=%.4f，recall1=%.4f，balanced=%.4f"
      % (pi1, acc_t, r0_t, r1_t, bal_t))
print("[加权] w1/w0=%.3f：acc=%.4f，recall0=%.4f，recall1=%.4f，balanced=%.4f"
      % (pi0 / pi1, acc_w, r0_w, r1_w, bal_w))

# 加权解 vs 未加权 + 阈值：参数与决策的逐点一致性
print("[等价] 权重向量相对差=%.4f；偏置差 b_w-b_u=%.4f（log(pi0/pi1)=%.4f）"
      % (np.linalg.norm(w_w - w_u) / np.linalg.norm(w_u),
         b_w - b_u, np.log(pi0 / pi1)))
print("[等价] 未加权阈值 %.3f 与加权 0.5 的决策不一致率=%.5f"
      % (pi1, np.mean((p_u > pi1) != (p_w > 0.5))))
print("[偏置] 未加权 b=%.4f，加权 b=%.4f，差=%.4f（log(pi0/pi1)=%.4f）"
      % (b_u, b_w, b_w - b_u, np.log(pi0 / pi1)))

# ---------------- 梯度因子 ----------------
print("[梯度] y=1 时：p=1e-3/0.01/0.1/0.5 -> CE 梯度因子 1-p 与 ACC 因子 p(1-p)")
for pv in [1e-3, 0.01, 0.1, 0.5]:
    print("  p=%.3f：CE=%.6f，ACC=%.6f，比值=%.1f"
          % (pv, 1 - pv, pv * (1 - pv), (1 - pv) / (pv * (1 - pv))))

# ---------------- 光滑 F1 给出的权重 ----------------
tp = np.sum(yte * p_w)
f1_smooth = 2 * tp / (yte.sum() + p_w.sum())
print("[F1] smooth F1=%.4f -> 正类权重 1-F1/2=%.4f，负类权重 F1/2=%.4f"
      % (f1_smooth, 1 - f1_smooth / 2, f1_smooth / 2))

# ---------------- 作图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

ax = axes[0]
ax.scatter(X0[:1500, 0], X0[:1500, 1], s=4, alpha=0.3, label="class 0 (90%)")
ax.scatter(X1[:400, 0], X1[:400, 1], s=6, alpha=0.6, label="class 1 (10%)")
xx = np.linspace(-4, 6, 200)
for w, b, c, lab in [(w_u, b_u, "tab:blue", "unweighted"),
                     (w_w, b_w, "tab:red", "weighted")]:
    ax.plot(xx, -(w[0] * xx + b) / w[1], color=c, lw=2, label=lab)
ax.set_xlim(-4, 6); ax.set_ylim(-4, 4)
ax.set_title("(a) decision boundaries")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1]
names = ["unweighted", "threshold=$\\pi_1$", "weighted"]
vals = [bal_u, bal_t, bal_w]
bars = ax.bar(names, vals, color=["tab:gray", "tab:orange", "tab:green"])
ax.set_ylim(0, 1.05); ax.set_ylabel("balanced accuracy")
ax.set_title("(b) three knobs, one balanced accuracy")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.02, "%.3f" % v,
            ha="center", fontsize=9)
ax.grid(alpha=0.3, axis="y")

ax = axes[2]
ps = np.logspace(-4, 0, 200)
ax.loglog(ps, 1 - ps, label="CE factor $1-p$")
ax.loglog(ps, ps * (1 - ps), label="ACC factor $p(1-p)$")
ax.set_xlabel("$p$ (y=1)"); ax.set_ylabel("gradient factor")
ax.set_title("(c) smooth accuracy collapses at small $p$")
ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_04_08_imbalance_weights.png", dpi=150, bbox_inches="tight")
plt.close()
print("图片已保存: fig_04_08_imbalance_weights.png")
