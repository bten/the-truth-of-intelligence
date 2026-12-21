# -*- coding: utf-8 -*-
"""
P-tuning：把"模版搜索"变成连续参数优化

参考：苏剑林《P-tuning：自动构建模版，释放语言模型潜能》
      https://spaces.ac.cn/archives/8295

要点：
  PET 在离散 token 空间里搜索模版，候选数是 |pool|^m，且目标不可微；
  P-tuning 让模版槽位取连续向量 P in R^{m x d}，只优化 P（小样本）
  或放开全部权重（大样本），于是模版构建变成梯度下降。
  再用一个小 MLP 做重参数化 P = W2 tanh(W1 z + b1) + b2（z 固定），
  把优化限制在低维流形上，相当于对 P 施加先验。

本脚本在一个冻结的单头注意力编码器上比较：
  1) 离散模版穷举的最优损失；
  2) 直接优化连续 prompt 的损失与收敛步数；
  3) MLP 重参数化的损失、收敛步数与梯度校验。
标签由一个"词表里不存在的"连续 prompt 生成，因此离散搜索注定有天花板。

运行：python ch20_ptuning.py
"""

import os
import itertools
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

rng = np.random.default_rng(3)
out_dir = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 冻结模型：单头自注意力 + 均值池化 + 线性标签头
# ----------------------------------------------------------------------
V, d, n_sent, m = 40, 16, 5, 3
N = 160
E = rng.normal(size=(V, d)) * 0.6
Wq = rng.normal(size=(d, d)) / np.sqrt(d)
Wk = rng.normal(size=(d, d)) / np.sqrt(d)
Wv = rng.normal(size=(d, d)) / np.sqrt(d)
C = rng.normal(size=(d, 2)) * 0.7

sent = rng.integers(0, V, size=(N, n_sent))
S = E[sent]                                   # (N, n, d)
seq = m + n_sent

def forward(P):
    """P: (m, d)。返回 logits 与反向所需的 cache"""
    X = np.concatenate([np.broadcast_to(P[None], (N, m, d)), S], axis=1)   # (N, seq, d)
    Q, K, Vv = X @ Wq, X @ Wk, X @ Wv
    A = Q @ K.transpose(0, 2, 1) / np.sqrt(d)
    A -= A.max(-1, keepdims=True)
    A = np.exp(A)
    A /= A.sum(-1, keepdims=True)
    H = A @ Vv
    h = H.mean(1)
    logits = h @ C
    return logits, (X, Q, K, Vv, A)

def loss_and_grad_P(P):
    logits, (X, Q, K, Vv, A) = forward(P)
    logits = logits - logits.max(1, keepdims=True)
    prob = np.exp(logits)
    prob /= prob.sum(1, keepdims=True)
    loss = -np.log(prob[np.arange(N), y] + 1e-12).mean()
    dlogit = (prob - np.eye(2)[y]) / N
    dh = dlogit @ C.T                                    # (N, d)
    dH = np.broadcast_to(dh[:, None, :] / seq, Vv.shape)
    dA = dH @ Vv.transpose(0, 2, 1)
    dV = A.transpose(0, 2, 1) @ dH
    dS_ = A * (dA - (dA * A).sum(-1, keepdims=True))
    dQ = dS_ @ K / np.sqrt(d)
    dK = dS_.transpose(0, 2, 1) @ Q / np.sqrt(d)
    dX = dQ @ Wq.T + dK @ Wk.T + dV @ Wv.T
    dP = dX[:, :m].sum(0)
    return loss, dP

# 由一个连续（词表外）的"神谕 prompt"生成标签，并加 5% 标签噪声
P_star = rng.normal(size=(m, d)) * 0.9
logits_star, _ = forward(P_star)
y = logits_star.argmax(1)
flip = rng.random(N) < 0.05
y[flip] = 1 - y[flip]

def eval_loss(P):
    return loss_and_grad_P(P)[0]

# ----------------------------------------------------------------------
# 1) 离散模版穷举
# ----------------------------------------------------------------------
pool = list(range(8))                     # 只能从 8 个模版 token 里选
combos = list(itertools.product(pool, repeat=m))
disc_losses = np.array([eval_loss(E[list(c)]) for c in combos])
best_disc = disc_losses.min()
best_combo = combos[int(disc_losses.argmin())]
print("=== 离散模版穷举（%d 个候选）===" % len(combos))
print("最优离散模版 %s：损失 = %.4f" % (best_combo, best_disc))
print("损失中位数 = %.4f，最优只比中位数好 %.1f%%"
      % (np.median(disc_losses), 100 * (1 - best_disc / np.median(disc_losses))))

# ----------------------------------------------------------------------
# 2) 直接优化连续 prompt
# ----------------------------------------------------------------------
def train_direct(steps=500, lr=0.5):
    P = np.zeros((m, d))
    losses = []
    for _ in range(steps):
        loss, gP = loss_and_grad_P(P)
        losses.append(loss)
        P -= lr * gP
    return P, losses

P_dir, loss_dir = train_direct()
print("\n=== 连续 prompt ===")
print("直接优化 500 步：损失 %.4f（离散最优 %.4f，降低 %.1f%%）"
      % (loss_dir[-1], best_disc, 100 * (1 - loss_dir[-1] / best_disc)))
print("|P*| = %.3f，学到的 |P| = %.3f（连续解可以落在词表之外）"
      % (np.linalg.norm(P_star), np.linalg.norm(P_dir)))

# ----------------------------------------------------------------------
# 3) MLP 重参数化：P = W2 tanh(W1 z + b1) + b2
# ----------------------------------------------------------------------
HID = 6
z = rng.normal(size=m * d)
def init_theta():
    return {
        "W1": rng.normal(size=(HID, m * d)) / np.sqrt(m * d),
        "b1": np.zeros(HID),
        "W2": rng.normal(size=(m * d, HID)) / np.sqrt(HID),
        "b2": np.zeros(m * d),
    }

def reparam_forward(theta):
    a = theta["W1"] @ z + theta["b1"]
    t = np.tanh(a)
    P = (theta["W2"] @ t + theta["b2"]).reshape(m, d)
    return P, t

def reparam_grad(theta, gP):
    P, t = reparam_forward(theta)
    gvec = gP.reshape(-1)
    g = {"W2": np.outer(gvec, t), "b2": gvec}
    gt = theta["W2"].T @ gvec
    ga = gt * (1 - t ** 2)
    g["W1"] = np.outer(ga, z)
    g["b1"] = ga
    return g

theta = init_theta()
loss_rep = []
for _ in range(500):
    P, _ = reparam_forward(theta)
    loss, gP = loss_and_grad_P(P)
    loss_rep.append(loss)
    g = reparam_grad(theta, gP)
    for k in theta:
        theta[k] -= 0.2 * g[k]

# 梯度校验（中心差分）
P0, _ = reparam_forward(theta)
_, gP0 = loss_and_grad_P(P0)
g_ana = reparam_grad(theta, gP0)
eps = 1e-6
checks = []
for name in ("W1", "W2", "b1", "b2"):
    for _ in range(2):
        idx = tuple(rng.integers(0, s) for s in theta[name].shape)
        old = theta[name][idx]
        theta[name][idx] = old + eps
        lp = eval_loss(reparam_forward(theta)[0])
        theta[name][idx] = old - eps
        lm = eval_loss(reparam_forward(theta)[0])
        theta[name][idx] = old
        num = (lp - lm) / (2 * eps)
        checks.append(abs(num - g_ana[name][idx]) / (abs(num) + 1e-12))

n_theta = sum(v.size for v in theta.values())
print("\n=== MLP 重参数化（%d 个参数，%d 个输出维度）===" % (n_theta, m * d))
print("500 步后损失 %.4f，相对离散最优降低 %.1f%%"
      % (loss_rep[-1], 100 * (1 - loss_rep[-1] / best_disc)))
print("梯度校验：最大相对误差 %.2e（中心差分 eps=1e-6）" % max(checks))
print("注意：重参数化参数（%d）多于 prompt 本身（%d），它换来的是"
      "低维平滑先验，而不是省参数" % (n_theta, m * d))

def first_below(curve, thr):
    idx = np.where(np.array(curve) < thr)[0]
    return int(idx[0]) + 1 if len(idx) else -1
thr = 0.9 * best_disc
print("首次低于 0.9*离散最优：直接优化第 %d 步，重参数化第 %d 步"
      % (first_below(loss_dir, thr), first_below(loss_rep, thr)))

# ----------------------------------------------------------------------
# 4. 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
axes[0].hist(disc_losses, bins=40, color="#8c8c8c", alpha=0.85)
axes[0].axvline(best_disc, color="#2b6cb0", ls="--", label="离散最优 %.3f" % best_disc)
axes[0].axvline(loss_dir[-1], color="#2f855a", label="连续最优 %.3f" % loss_dir[-1])
axes[0].set_xlabel("训练损失")
axes[0].set_ylabel("模版个数")
axes[0].set_title("离散模版空间：最优解也被词表锁住")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(loss_dir, label="直接优化 P（%d 维）" % (m * d), color="#2b6cb0")
axes[1].plot(loss_rep, label="MLP 重参数化（%d 维）" % n_theta, color="#dd6b20")
axes[1].axhline(best_disc, color="k", ls="--", label="离散最优")
axes[1].set_xlabel("训练步数")
axes[1].set_ylabel("训练损失")
axes[1].set_title("连续 prompt：跨过离散搜索的天花板")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_20_ptuning.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_20_ptuning.png")
