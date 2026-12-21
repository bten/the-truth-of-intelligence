"""验证 Infomorphic_Networks 的核心：信息瓶颈目标局部化到单个神经元。

全局信息瓶颈 L = I(X;Z) - beta*I(Z;Y)（压缩输入信息、保留任务信息）。
Infomorphic 把它局部化：每个神经元只优化自己的输出 Z_i = sigmoid(w_i . x) 的
    maximize  I(Z_i;Y) - beta * I(X;Z_i)
其中 Z_i 是 X 的确定函数，故 I(X;Z_i) = H(Z_i)（Z_i 的熵）。
这把"学习 = 压缩 + 预测"下推到单神经元局部目标（无需全局反向传播）。

本脚本纯 NumPy 验证：
1. 对精确 IB 目标 L(w) = I_bin(Z;Y) - beta*H_bin(Z) 做有限差分优化；
   beta 越大压缩越强：I(Z;Y) 与 H(Z) 同步下降，任务准确率从 ~1 降到 ~0.5；
2. 信息平面：不同 beta 下 (H(Z), I(Z;Y)) 扫出 IB 权衡曲线；
3. 多个局部神经元组合的预测接近全局逻辑回归基线。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(43)

# ---- 数据：Y 由单一线性方向决定（单神经元可学），其余维为无关噪声 ----
n, d = 4000, 6
X = rng.normal(0, 1, (n, d))
w_true = np.zeros(d); w_true[0] = 1.0
Y = (X @ w_true + 0.2 * rng.normal(size=n) > 0).astype(int)

NBINS = 12


def ib_stats(w):
    """返回 (I_bin(Z;Y), H_bin(Z))，Z=sigmoid(w.x) 量化到 NBINS 桶"""
    z = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
    zb = np.clip((z * NBINS).astype(int), 0, NBINS - 1)
    joint = np.zeros((NBINS, 2))
    for k in range(NBINS):
        for j in range(2):
            joint[k, j] = np.mean((zb == k) & (Y == j))
    pz = joint.sum(axis=1); py = joint.sum(axis=0)
    mi = 0.0
    for k in range(NBINS):
        for j in range(2):
            p = joint[k, j]
            if p > 0 and pz[k] > 0 and py[j] > 0:
                mi += p * np.log2(p / (pz[k] * py[j]))
    hz = -np.sum(pz[pz > 0] * np.log2(pz[pz > 0]))
    return mi, hz


def objective(w, beta):
    mi, hz = ib_stats(w)
    return mi - beta * hz


def optimize(beta, steps=300, lr=0.3):
    """有限差分梯度上升"""
    w = rng.normal(0, 0.3, d)
    hist = []
    for _ in range(steps):
        g = np.zeros(d)
        for i in range(d):
            e = np.zeros(d); e[i] = 1e-3
            g[i] = (objective(w + e, beta) - objective(w - e, beta)) / (2e-3)
        w = w + lr * g
        w = np.clip(w, -5, 5)
        mi, hz = ib_stats(w)
        hist.append((mi, hz))
    return w, np.array(hist)


def accuracy_of(w):
    """I(Z;Y) 对 w 与 -w 不变，但阈值方向相反；报告对齐后的准确率"""
    pred = (X @ w > 0).astype(int)
    return max(np.mean(pred == Y), np.mean(1 - pred == Y))


def aligned(w):
    """把 w 对齐到与真方向同向（点积为正）"""
    return w if w @ w_true >= 0 else -w


print("=== 1. beta 控制的 IB 权衡 ===")
results = {}
for beta in [0.0, 0.1, 0.5, 2.0]:
    w, hist = optimize(beta)
    w = aligned(w)
    mi, hz = ib_stats(w)
    acc = accuracy_of(w)
    results[beta] = (w, hist, acc)
    print(f"beta={beta:4.1f}: I(Z;Y)={mi:.4f}, H(Z)={hz:.4f}, "
          f"L={objective(w,beta):.4f}, 准确率={acc:.4f}, ||w||={np.linalg.norm(w):.3f}")

# ---- 2. 信息平面 ----
print("\n=== 2. 信息平面：beta 增大沿压缩方向移动 ===")
for beta in [0.0, 0.1, 0.5, 2.0]:
    mi, hz = ib_stats(results[beta][0])
    print(f"beta={beta:4.1f}: (H(Z)={hz:.3f}, I(Z;Y)={mi:.3f})")

# ---- 3. 多局部神经元组合 vs 全局基线 ----
print("\n=== 3. 局部神经元组合 vs 全局逻辑回归 ===")
probs = []
for beta in [0.0, 0.1, 0.5]:
    w = results[beta][0]
    probs.append(1 / (1 + np.exp(-np.clip(X @ w, -30, 30))))
combined = np.mean(probs, axis=0)
acc_local = max(np.mean((combined > 0.5).astype(int) == Y),
                np.mean((combined <= 0.5).astype(int) == Y))
# 全局逻辑回归基线（迭代求解）
Wg = np.linalg.lstsq(np.c_[X, np.ones(n)], Y, rcond=None)[0]
acc_global = np.mean((np.c_[X, np.ones(n)] @ Wg > 0.5).astype(int) == Y)
print(f"局部 IB 神经元组合准确率 = {acc_local:.4f}")
print(f"全局逻辑回归准确率 = {acc_global:.4f}")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
ax = axes[0]
for beta in [0.0, 0.1, 0.5, 2.0]:
    ax.plot(results[beta][1][:, 0], label=f'beta={beta}')
ax.set_xlabel('训练步'); ax.set_ylabel('I(Z;Y)'); ax.set_title('(a) 任务信息上升'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1]
for beta in [0.0, 0.1, 0.5, 2.0]:
    ax.plot(results[beta][1][:, 1], label=f'beta={beta}')
ax.set_xlabel('训练步'); ax.set_ylabel('H(Z) = I(X;Z)'); ax.set_title('(b) beta↑ 压缩更强'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[2]
pts = np.array([[ib_stats(results[b][0])[1], ib_stats(results[b][0])[0]] for b in [0.0, 0.1, 0.5, 2.0]])
ax.plot(pts[:, 0], pts[:, 1], 'o-', color='tab:purple', lw=2)
for (h, m), b in zip(pts, [0.0, 0.1, 0.5, 2.0]):
    ax.annotate(f'β={b}', (h, m), fontsize=8)
ax.set_xlabel('H(Z) (压缩)'); ax.set_ylabel('I(Z;Y) (预测)')
ax.set_title('(c) 信息平面 IB 权衡曲线'); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig_05_10_infomorphic_ib.png'), dpi=130, bbox_inches='tight')
print("配图已保存")
