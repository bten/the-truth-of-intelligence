# -*- coding: utf-8 -*-
"""
ChildTuning：把 Dropout 加到梯度上，到底发生了什么？

参考：苏剑林《ChildTuning：试试把Dropout加到梯度上去？》
      https://spaces.ac.cn/archives/8764

三个可验证的结论：
  1) 梯度 Dropout g -> g * eps / p 保持均值、放大方差：
         E[g eps / p] = mu,
         Var[g eps / p] = sigma^2 + (1-p)/p * (mu^2 + sigma^2) >= sigma^2.
  2) 但在 Adam 下，长期更新量变成原来的 sqrt(p) 倍：
         eta E[g]/sqrt(E[g^2])  ->  eta sqrt(p) E[g]/sqrt(E[g^2]),
     即梯度 Dropout 等价于把学习率乘 sqrt(p)，而不是"增大更新噪声"。
  3) ChildTuning-D 用 Fisher 信息 F_i = (1/n) sum_j (d log p(y_j|x_j)/d theta_i)^2
     选 top-p 参数，并令 g <- g * M / p，则 E[g * M / p] = g，更新无偏。

运行：python ch20_child_tuning.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams["axes.unicode_minus"] = False
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(1)
out_dir = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 1. 均值不变、方差放大：蒙特卡洛核对
# ----------------------------------------------------------------------
mu, sigma = 0.3, 0.5
N = 400000
g = rng.normal(mu, sigma, size=N)

p_grid = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
print("=== 梯度 Dropout 的均值与方差（mu=%.1f, sigma=%.1f）===" % (mu, sigma))
var_emp, var_th = [], []
for p in p_grid:
    eps = (rng.random(N) < p).astype(float)
    gd = g * eps / p
    var_emp.append(gd.var())
    var_th.append(sigma ** 2 + (1 - p) / p * (mu ** 2 + sigma ** 2))
    print("p=%.2f: 均值 %.5f（理论 %.5f），方差 %.5f（理论 %.5f）"
          % (p, gd.mean(), mu, gd.var(), var_th[-1]))

# ----------------------------------------------------------------------
# 2. Adam 下等价于学习率 sqrt(p)：常数梯度的稳态步长
# ----------------------------------------------------------------------
def adam_step(theta, m, v, grad, t, lr=0.05, b1=0.9, b2=0.999, eps=1e-8):
    m = b1 * m + (1 - b1) * grad
    v = b2 * v + (1 - b2) * grad ** 2
    mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
    return theta - lr * mh / (np.sqrt(vh) + eps), m, v

print("\n=== Adam + 梯度 Dropout：稳态步长比 ===")
print("理论预测：|Delta theta_drop| / |Delta theta| = sqrt(p)")
for p in (0.04, 0.25, 0.64):
    th_a, m_a, v_a = 0.0, 0.0, 0.0
    th_b, m_b, v_b = 0.0, 0.0, 0.0
    gconst = 0.7
    for t in range(1, 3001):
        th_a, m_a, v_a = adam_step(th_a, m_a, v_a, gconst, t)
        eps = 1.0 if rng.random() < p else 0.0
        th_b, m_b, v_b = adam_step(th_b, m_b, v_b, gconst * eps / p, t)
    # 用最后 1000 步的平均步长比较
    th_a2, m_a2, v_a2 = th_a, m_a, v_a
    th_b2, m_b2, v_b2 = th_b, m_b, v_b
    da, db = [], []
    for t in range(3001, 4001):
        na, m_a2, v_a2 = adam_step(th_a2, m_a2, v_a2, gconst, t)
        eps = 1.0 if rng.random() < p else 0.0
        nb, m_b2, v_b2 = adam_step(th_b2, m_b2, v_b2, gconst * eps / p, t)
        da.append(abs(na - th_a2))
        db.append(abs(nb - th_b2))
        th_a2, th_b2 = na, nb
    print("p=%.2f: 实测步长比 %.4f，理论 sqrt(p) = %.4f"
          % (p, np.mean(db) / np.mean(da), np.sqrt(p)))

# ----------------------------------------------------------------------
# 3. Fisher 选择：无偏 mask / p，以及覆盖率
# ----------------------------------------------------------------------
# 一个线性 softmax 模型：参数 theta = (W, b)，d=20 个特征
n_cls, d = 3, 20

def fisher_scores(W, X, y):
    """F_i = (1/n) sum_j (d log p(y_j|x_j) / d theta_i)^2，逐分量计算"""
    logits = X @ W                      # n x C
    logits -= logits.max(1, keepdims=True)
    prob = np.exp(logits)
    prob /= prob.sum(1, keepdims=True)
    onehot = np.eye(n_cls)[y]
    # d log p / d logits = onehot - prob
    dlogit = onehot - prob              # n x C
    # 对 W 的每个分量 (a, c): sum_j dlogit[j,c] * X[j,a]
    grad = np.einsum("jc,ja->ac", dlogit, X) / len(X)
    return grad ** 2

# 生成数据：只有前 6 个特征真正决定标签，其余是噪声
n = 600
X = rng.normal(size=(n, d))
W_true = np.zeros((d, n_cls))
W_true[:6, 0] = [1.2, 0.8, -1.0, 0.5, -0.7, 0.9]
W_true[:6, 1] = [-0.9, 1.1, 0.4, -0.6, 0.8, -0.5]
W_true[:6, 2] = [0.2, -0.3, 1.3, -0.9, 0.1, 0.6]
W = W_true.copy()
y = (X @ W_true).argmax(1)                 # 标签只由前 6 维决定
F = fisher_scores(W, X, y)
flat = np.sort(F.ravel())[::-1]
top = int(0.2 * flat.size)
print("\n=== ChildTuning-D：Fisher 选择 top-20% ===")
print("被选中的 20%% 参数覆盖 Fisher 总量的 %.2f%%"
      % (100 * flat[:top].sum() / flat.sum()))
print("被选中的分量中，来自真实特征（前 6 维）的比例：%.2f%%"
      % (100 * (np.argsort(F.ravel())[::-1][:top] // n_cls < 6).mean()))

# mask/p 的无偏性：对固定梯度 g，随机 mask 的期望等于 g
gvec = rng.normal(size=2000)
p = 0.2
samples = (gvec[None, :] * (rng.random((20000, 2000)) < p) / p)
estimate = samples.mean(0)
mc_se = samples.std(0) / np.sqrt(samples.shape[0])
dev = np.abs(estimate - gvec)
print("mask/p 的偏差 max|E[g*M/p]-g| = %.2e，蒙特卡洛标准误 max = %.2e"
      % (dev.max(), mc_se.max()))
print("偏差/标准误 = %.2f（同量级即说明无偏，残余只是采样噪声）"
      % (dev.max() / mc_se.max()))

# ----------------------------------------------------------------------
# 4. 训练曲线：全参数 vs 随机 20% vs Fisher top-20%
# ----------------------------------------------------------------------
def train(mask, steps=400, lr=0.5):
    Wg = rng.normal(scale=0.01, size=(d, n_cls))
    losses, accs = [], []
    for _ in range(steps):
        logits = X @ Wg
        logits -= logits.max(1, keepdims=True)
        prob = np.exp(logits)
        prob /= prob.sum(1, keepdims=True)
        loss = -np.log(prob[np.arange(n), y] + 1e-12).mean()
        losses.append(loss)
        accs.append((prob.argmax(1) == y).mean())
        dlogit = (prob - np.eye(n_cls)[y]) / n
        grad = X.T @ dlogit
        Wg -= lr * grad * mask / (mask.mean() if mask.mean() > 0 else 1.0)
    return losses, accs

mask_full = np.ones((d, n_cls))
mask_rand = (rng.random((d, n_cls)) < 0.2).astype(float)
order = np.argsort(F.ravel())[::-1]
mask_fisher = np.zeros(d * n_cls)
mask_fisher[order[:top]] = 1.0
mask_fisher = mask_fisher.reshape(d, n_cls)

loss_f, acc_f = train(mask_full)
loss_r, acc_r = train(mask_rand)
loss_d, acc_d = train(mask_fisher)
print("\n=== 400 步后的训练损失 / 准确率 ===")
print("全参数      : loss %.4f, acc %.4f" % (loss_f[-1], acc_f[-1]))
print("随机 20%%    : loss %.4f, acc %.4f" % (loss_r[-1], acc_r[-1]))
print("Fisher top20: loss %.4f, acc %.4f" % (loss_d[-1], acc_d[-1]))

# ----------------------------------------------------------------------
# 5. 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

pg = np.linspace(0.02, 1.0, 100)
axes[0].plot(pg, sigma ** 2 + (1 - pg) / pg * (mu ** 2 + sigma ** 2),
             "b-", label="理论 Var = sigma^2 + (1-p)/p (mu^2+sigma^2)")
axes[0].plot(p_grid, var_emp, "ro", label="蒙特卡洛")
axes[0].axhline(sigma ** 2, color="k", ls="--", label="原方差 sigma^2")
axes[0].set_xlabel("保留比例 p")
axes[0].set_ylabel("梯度方差")
axes[0].set_title("梯度 Dropout 只放大方差，不改变均值")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(loss_f, label="全参数", color="#2b6cb0")
axes[1].plot(loss_r, label="随机 20%", color="#8c8c8c", ls="--")
axes[1].plot(loss_d, label="Fisher top-20%", color="#dd6b20")
axes[1].set_xlabel("训练步数")
axes[1].set_ylabel("训练损失")
axes[1].set_title("按 Fisher 选子网络：收敛更稳、精度不掉")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_20_child_tuning.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_20_child_tuning.png")
