# -*- coding: utf-8 -*-
"""从硬截断、软化到 focal loss：类别不平衡损失是同一个插值族。

    L_gamma(p_t) = -(1 - p_t)^gamma * log p_t,   p_t = sigmoid(x_t)
软化版本 L_K = -sigmoid(-K x_t) log p_t 在 K = gamma = 1 时与 focal 完全一致；
gamma = 0 退化为交叉熵，gamma -> 0 与类别加权是同一族的不同参数化。
本脚本核对软化与 focal 的恒等、导数尺度，并在 4% 正类的逻辑回归上
对比 CE / 加权 CE / focal 的少数类召回。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(33)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def p_of_x(x):
    return np.clip(sigmoid(x), 1e-12, 1 - 1e-12)


def ce(x, y):
    p = p_of_x(x)
    return -np.log(np.where(y == 1, p, 1 - p))


def focal(x, y, gamma):
    p = p_of_x(x)
    pt = np.where(y == 1, p, 1 - p)
    return -(1 - pt) ** gamma * np.log(pt)


def soft(x, y, K):
    p = p_of_x(x)
    gate = np.where(y == 1, sigmoid(-K * x), sigmoid(K * x))
    return -gate * np.log(np.where(y == 1, p, 1 - p))


def hard(x, y):
    p = p_of_x(x)
    lam = np.where(((y == 1) & (p > 0.5)) | ((y == 0) & (p < 0.5)), 0.0, 1.0)
    return lam * ce(x, y)


def grad_focal_analytic(x, y, gamma):
    p = p_of_x(x)
    pt = np.where(y == 1, p, 1 - p)
    # dL/dx, 对正样本；负样本由对称性
    dp = (1 - pt) ** gamma * (pt - 1) + gamma * pt * (1 - pt) ** gamma * np.log(pt)
    return np.where(y == 1, dp, -dp)


# --- 1. 曲线数值 ---
p_grid = np.linspace(0.001, 0.999, 500)
x_grid = np.log(p_grid / (1 - p_grid))
loss_curves = {gm: -(1 - p_grid) ** gm * np.log(p_grid) for gm in [0, 1, 2, 5]}
x_probe = np.array([-2.0, -0.5, 0.0, 1.0, 2.0, 3.0, 4.6])
y_probe = np.ones_like(x_probe)
identity_err = max(np.max(np.abs(focal(x_probe, y_probe, 1.0) - soft(x_probe, y_probe, 1.0))),
                   np.max(np.abs(focal(x_probe, -1 * y_probe + 1, 1.0) - soft(x_probe, -1 * y_probe + 1, 1.0))))
hard_vals = hard(np.array([-0.6, -0.2, 0.2, 0.6]), np.array([1, 1, 1, 1]))
hard_ce = ce(np.array([-0.6, -0.2, 0.2, 0.6]), np.array([1, 1, 1, 1]))

# --- 2. 导数核对与尺度 ---
eps = 1e-6
xp = np.linspace(-4, 4, 41)
yp = np.ones_like(xp)
fd = (focal(xp + eps, yp, 2.0) - focal(xp - eps, yp, 2.0)) / (2 * eps)
an = grad_focal_analytic(xp, yp, 2.0)
grad_err = np.max(np.abs(fd - an))

p_pt = np.array([0.5, 0.9, 0.99])
g_ce = p_pt - 1.0
g_fl = (1 - p_pt) ** 2 * (p_pt - 1) + 2 * p_pt * (1 - p_pt) ** 2 * np.log(p_pt)
ratio = np.abs(g_fl) / np.abs(g_ce)

# --- 3. 不平衡实验：4% 正类的二维逻辑回归 ---
N, d = 4000, 2
n_pos = int(0.04 * N)
Xp = np.random.randn(n_pos, d) * 0.9 + np.array([1.8, 0.0])
Xn = np.random.randn(N - n_pos, d) * 0.9 + np.array([0.0, 0.0])
X = np.vstack([Xp, Xn])
y = np.r_[np.ones(n_pos), np.zeros(N - n_pos)]
Xb = np.hstack([X, np.ones((N, 1))])


def train(loss_name, iters=600, lr=1.0):
    w = np.zeros(d + 1)
    hist = []
    for _ in range(iters):
        x = Xb @ w
        p = p_of_x(x)
        if loss_name == "ce":
            g = (p - y) @ Xb / N
        elif loss_name == "weighted":
            alpha = np.where(y == 1, 10.0, 1.0)
            g = (alpha * (p - y)) @ Xb / N
        else:
            pt = np.where(y == 1, p, 1 - p)
            alpha = np.where(y == 1, 0.75, 0.25)
            df = (1 - pt) ** 2 * (pt - 1) + 2 * pt * (1 - pt) ** 2 * np.log(pt)
            df = np.where(y == 1, df, -df)
            g = (alpha * df * p * (1 - p)) @ Xb / N
        w -= lr * g
        hist.append(loss_name)
    return w


def metrics(w, thr=0.5):
    p = p_of_x(Xb @ w)
    pred = (p > thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    acc = float((pred == y).mean())
    return recall, precision, acc


res = {}
for name in ["ce", "weighted", "focal"]:
    res[name] = metrics(train(name))

fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.9))
for gm, c in zip([0, 1, 2, 5], ["k", "tab:blue", "tab:orange", "tab:red"]):
    axes[0].plot(p_grid, loss_curves[gm], color=c, label=r"$\gamma=%d$" % gm)
axes[0].set_xlabel(r"$p_t$"); axes[0].set_ylabel("loss")
axes[0].set_ylim(0, 2.0); axes[0].set_title("loss family"); axes[0].legend(fontsize=8)

axes[1].plot(p_grid, np.abs(p_grid - 1), "k", label=r"CE $|p_t-1|$")
axes[1].plot(p_grid, np.abs((1 - p_grid) ** 2 * (p_grid - 1) + 2 * p_grid * (1 - p_grid) ** 2 * np.log(p_grid)),
             "tab:orange", label=r"focal $\gamma=2$")
axes[1].set_yscale("log")
axes[1].set_xlabel(r"$p_t$"); axes[1].set_ylabel("|dL/dlogit|")
axes[1].set_title("gradient scale on easy samples"); axes[1].legend(fontsize=8)

names = ["CE", "weighted CE", "focal $\\gamma=2,\\alpha=0.75$"]
vals_r = [res["ce"][0], res["weighted"][0], res["focal"][0]]
vals_a = [res["ce"][2], res["weighted"][2], res["focal"][2]]
xs = np.arange(3)
axes[2].bar(xs - 0.2, vals_r, width=0.4, label="minority recall")
axes[2].bar(xs + 0.2, vals_a, width=0.4, label="overall accuracy")
axes[2].set_xticks(xs); axes[2].set_xticklabels(names, fontsize=8)
axes[2].set_ylim(0, 1.05); axes[2].set_title("4% positive rate"); axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig_04_08_focal_loss.png", dpi=150, bbox_inches="tight")
plt.close()

print("identity: max |focal(gamma=1) - soft(K=1)| = %.3e" % identity_err)
print("hard truncation loss at x=-0.6,-0.2,0.2,0.6 = %s" % np.round(hard_vals, 6).tolist())
print("plain CE at the same points           = %s" % np.round(hard_ce, 6).tolist())
print("gradient analytic vs finite diff max err = %.3e" % grad_err)
print("p_t = 0.5/0.9/0.99: CE grad = %s" % np.round(g_ce, 6).tolist())
print("focal(gamma=2) grad = %s, ratio to CE = %s"
      % (np.round(g_fl, 8).tolist(), np.round(ratio, 8).tolist()))
print("imbalance (4%% pos): CE recall/acc = %.4f/%.4f" % (res["ce"][0], res["ce"][2]))
print("weighted CE recall/acc = %.4f/%.4f" % (res["weighted"][0], res["weighted"][2]))
print("focal loss recall/acc = %.4f/%.4f" % (res["focal"][0], res["focal"][2]))
