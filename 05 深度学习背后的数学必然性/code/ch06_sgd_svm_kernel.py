"""SGD 学到的模型为什么近似一个核机器（SVM）。

梯度流 df/dt = sum_i alpha_i K(x, x_i) 的一阶离散版本：
    f_{t+1}(x) - f_t(x) ~= -eta * sum_i r_i(t) K_t(x, x_i)
把整条轨迹的增量累加，就得到 f_T(x) = f_0(x) + sum_t sum_i alpha_i(t) K_t(x, x_i)。
本脚本用一个宽度 8 的 tanh 网络逐项核对这个恒等式，并考察误差如何随学习率变化。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

# ---------- 数据 ----------
xtr = np.linspace(-1.0, 1.0, 12)
ytr = np.sin(2.0 * xtr) + 0.3 * xtr
xte = np.linspace(-1.1, 1.1, 40)

H = 8
W1 = rng.normal(0.0, 1.0, H)
b1 = rng.normal(0.0, 0.5, H)
w2 = rng.normal(0.0, 1.0 / np.sqrt(H), H)
b2 = 0.0


def forward(x):
    x = np.atleast_1d(x)
    h = np.tanh(np.outer(x, W1) + b1)
    f = h @ w2 + b2
    delta = (1.0 - h ** 2) * w2
    return f, h, delta


def ntk(xa, xb):
    """Neural Tangent Kernel: <grad_theta f(xa), grad_theta f(xb)>。"""
    _, ha, da = forward(xa)
    _, hb, db = forward(xb)
    return ha @ hb.T + 1.0 + (1.0 + np.outer(xa, xb)) * (da @ db.T)


def grad_loss(x, y):
    f, h, delta = forward(x)
    r = f - y
    gW1 = (r[:, None] * delta * x[:, None]).sum(0)
    gb1 = (r[:, None] * delta).sum(0)
    gw2 = (r[:, None] * h).sum(0)
    gb2 = r.sum()
    return gW1, gb1, gw2, gb2


def train(eta, steps, record=False):
    global W1, b1, w2, b2
    W1 = rng.normal(0.0, 1.0, H)
    b1 = rng.normal(0.0, 0.5, H)
    w2 = rng.normal(0.0, 1.0 / np.sqrt(H), H)
    b2 = 0.0
    f0 = forward(xte)[0].copy()
    pred = np.zeros_like(f0)          # 核机器预测的累计增量
    losses = []
    for _ in range(steps):
        pred += -eta * (ntk(xte, xtr) @ (forward(xtr)[0] - ytr))
        gW1, gb1, gw2, gb2 = grad_loss(xtr, ytr)
        W1 -= eta * gW1
        b1 -= eta * gb1
        w2 -= eta * gw2
        b2 -= eta * gb2
        losses.append(0.5 * np.mean((forward(xtr)[0] - ytr) ** 2))
    actual = forward(xte)[0] - f0
    rel = np.abs(pred - actual).max() / np.abs(actual).max()
    return f0, forward(xte)[0], pred, rel, losses


# ---------- 非线性网络：核机器恒等式的误差随 eta 变化 ----------
etas = [0.001, 0.002, 0.01, 0.03]
results = {}
for eta in etas:
    f0, fT, pred, rel, losses = train(eta, 300)
    results[eta] = (f0, fT, pred, rel, losses)
    print(f"eta={eta:6.3f}  核机器重构最大相对误差={rel:.3e}  "
          f"终点损失={losses[-1]:.3e}")

# ---------- 线性模型：alpha_i 与 x 无关，重构是严格的 ----------
phi_tr = np.column_stack([np.ones_like(xtr), xtr, xtr ** 2])
phi_te = np.column_stack([np.ones_like(xte), xte, xte ** 2])
w = np.zeros(3)
f0_lin = phi_te @ w
alpha = np.zeros(len(xtr))
eta_l = 0.05
for _ in range(400):
    r = phi_tr @ w - ytr
    alpha += -eta_l * r
    w -= eta_l * (phi_tr.T @ r)
K_lin = phi_te @ phi_tr.T
recon_lin = f0_lin + K_lin @ alpha
rel_lin = np.abs(recon_lin - phi_te @ w).max() / np.abs(phi_te @ w).max()
print(f"线性模型（特征 [1,x,x^2]）：alpha 与 x 无关，终点重构相对误差={rel_lin:.3e}")

# ---------- 初始 NTK 的谱 ----------
K0 = ntk(xtr, xtr)
ev = np.linalg.eigvalsh(K0)
print(f"初始 NTK(12x12) 条件数={ev[-1]/max(ev[0],1e-12):.3f}，最小特征值={ev[0]:.3e}，"
      f"最大特征值={ev[-1]:.3f}")

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
ax = axes[0]
ax.plot(xtr, ytr, "ko", ms=5, label="train")
ax.plot(xte, results[0.01][0], "--", color="gray", label=r"$f_0$")
ax.plot(xte, results[0.01][1], "-", color="tab:blue", label=r"$f_T$ (GD)")
ax.plot(xte, results[0.01][0] + results[0.01][2], ":", color="tab:red",
        label="kernel machine")
ax.set_title(r"$\eta=0.01$: GD trajectory vs kernel reconstruction")
ax.set_xlabel("x")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.loglog(etas, [results[e][3] for e in etas], "o-")
ax.set_xlabel(r"learning rate $\eta$")
ax.set_ylabel("max relative error")
ax.set_title("Error of kernel identity scales with $\\eta$")
ax.grid(alpha=0.3, which="both")

ax = axes[2]
im = ax.imshow(K0, cmap="viridis")
ax.set_title("Initial NTK $K(x_i,x_j)$")
fig.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig("fig_05_06_sgd_svm_kernel.png", dpi=150, bbox_inches="tight")
print("saved fig_05_06_sgd_svm_kernel.png")
