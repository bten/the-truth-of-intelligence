"""
SimVQ：给编码表加一个线性变换 E = C W
参考：苏剑林《VQ的又一技巧：给编码表加一个线性变换》
      https://spaces.ac.cn/archives/10519

普通 VQ：E 的每一行独立更新，未被选中的编码当步梯度为零。
SimVQ：把编码表参数化为 E = C W。
  - 只训练 W（C 固定）：dL/dW = C^T G，ΔE = -η C C^T G，
    未被选中的编码也会被共享的 W 带着更新。
  - C、W 都训练：dL/dC = G W^T，dL/dW = C^T G，容量不受固定 C 限制。
运行：python ch10_vq_linear.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(20241106)
K, d = 24, 2

# ---------- 数据：三个分离的簇 ----------
centers = np.array([[-3.0, -3.0], [3.0, -3.0], [0.0, 3.0]])
X = np.concatenate([c + 0.7 * rng.normal(size=(200, d)) for c in centers], axis=0)
n = len(X)

C0 = 0.4 * rng.normal(size=(K, d))


def assign(E):
    return ((X[:, None, :] - E[None, :, :]) ** 2).sum(-1).argmin(1)


def grad_E(E, labels):
    """L = (1/n) sum_x ||x - e_{a(x)}||^2 对 E 的梯度。"""
    G = np.zeros_like(E)
    for k in range(K):
        m = labels == k
        if m.any():
            G[k] = (2.0 * m.sum() / n) * (E[k] - X[m].mean(0))
    return G


def loss(E, labels):
    return np.mean(((X - E[labels]) ** 2).sum(1))


# ---------- 1) 梯度公式核验 ----------
C, W = C0.copy(), np.eye(d)
E = C @ W
labels = assign(E)
G = grad_E(E, labels)
G_W = C.T @ G
G_C = G @ W.T
eps = 1e-6
fd_W = np.zeros_like(W)
fd_C = np.zeros_like(C)
for i in range(d):
    for j in range(d):
        Wp, Wm = W.copy(), W.copy()
        Wp[i, j] += eps
        Wm[i, j] -= eps
        fd_W[i, j] = (loss(C @ Wp, labels) - loss(C @ Wm, labels)) / (2 * eps)
for i in range(K):
    for j in range(d):
        Cp, Cm = C.copy(), C.copy()
        Cp[i, j] += eps
        Cm[i, j] -= eps
        fd_C[i, j] = (loss(Cp @ W, labels) - loss(Cm @ W, labels)) / (2 * eps)
print("dL/dW = C^T G check: relative error %.2e" % (np.linalg.norm(G_W - fd_W) / np.linalg.norm(fd_W)))
print("dL/dC = G W^T check: relative error %.2e" % (np.linalg.norm(G_C - fd_C) / np.linalg.norm(fd_C)))

# ---------- 2) 未被选中的编码也会更新 ----------
mask = np.zeros(K, bool)
mask[np.unique(labels)] = True
unselected = np.where(~mask)[0]
print("initial utilization: %d/%d codes selected" % (mask.sum(), K))
if len(unselected) > 0:
    k = unselected[0]
    dE_std = -0.05 * G[k]
    dE_sim = -0.05 * (C @ C.T @ G)[k]
    print("unselected code %d: ||Δe||_std=%.2e, ||Δe||_SimVQ=%.2e"
          % (k, np.linalg.norm(dE_std), np.linalg.norm(dE_sim)))
step_sim = -0.05 * (C @ C.T @ G)
print("all codes move under SimVQ: min ||Δe_k||=%.2e, max=%.2e"
      % (np.linalg.norm(step_sim, axis=1).min(), np.linalg.norm(step_sim, axis=1).max()))

# ---------- 3) 训练对比 ----------
def train(mode, steps=1500, lr=0.05):
    C, W = C0.copy(), np.eye(d)
    E = C.copy() if mode == "vq" else C @ W
    hist = []
    for _ in range(steps):
        labels = assign(E)
        G = grad_E(E, labels)
        if mode == "vq":
            E = E - lr * G
        elif mode == "w_only":
            W = W - lr * (C.T @ G)
            E = C @ W
        else:
            C = C - lr * (G @ W.T)
            W = W - lr * (C.T @ G)
            E = C @ W
        hist.append((loss(E, labels), len(np.unique(labels))))
    return E, np.array(hist)


E_vq, h_vq = train("vq")
E_w, h_w = train("w_only")
E_both, h_both = train("both")
print("VQ          final MSE=%.4f, utilization=%d/%d" % (h_vq[-1, 0], int(h_vq[-1, 1]), K))
print("SimVQ(W)    final MSE=%.4f, utilization=%d/%d" % (h_w[-1, 0], int(h_w[-1, 1]), K))
print("SimVQ(C+W)  final MSE=%.4f, utilization=%d/%d" % (h_both[-1, 0], int(h_both[-1, 1]), K))

# ---------- 4) 可视化 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

ax = axes[0]
ax.scatter(X[:, 0], X[:, 1], s=4, alpha=0.25, label="data")
ax.scatter(C0[:, 0], C0[:, 1], marker="x", s=50, label="initial codes")
ax.set_title("initial codebook")
ax.legend(fontsize=9)

ax = axes[1]
ax.scatter(X[:, 0], X[:, 1], s=4, alpha=0.2)
ax.scatter(E_vq[:, 0], E_vq[:, 1], c="tab:red", marker="x", s=50, label="VQ")
ax.scatter(E_both[:, 0], E_both[:, 1], c="tab:green", marker="^", s=40, label="SimVQ (C+W)")
ax.set_title("final codes")
ax.legend(fontsize=9)

ax = axes[2]
ax.plot(h_vq[:, 0], label="VQ")
ax.plot(h_w[:, 0], label="SimVQ (W only)")
ax.plot(h_both[:, 0], label="SimVQ (C+W)")
ax.set_xlabel("step")
ax.set_ylabel("MSE")
ax.set_yscale("log")
ax.set_title("reconstruction loss")
ax.legend(fontsize=9)

fig.tight_layout()
fig.savefig("fig_05_10_vq_linear.png", dpi=150)
print("saved fig_05_10_vq_linear.png")
