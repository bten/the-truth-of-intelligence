# -*- coding: utf-8 -*-
"""
《不可思议的Word2Vec》6.Keras版的Word2Vec
（苏剑林 https://spaces.ac.cn/archives/4515）

Keras 版的核心是"手写 Dense"：把目标词与 k 个随机负样本拼成一个抽样，
用 Embedding 层存 softmax 权重，只在这个抽样上做 softmax 与交叉熵，
目标词固定在第 0 位。脚本用 numpy 复现这个抽样 Dense 层，验证
(1) 它与完整 Dense 取对应行完全等价；(2) 降采样公式的保留率；
(3) 梯度与数值差分一致；(4) 目标位为 0 的标签约定。

运行：python ch03_w2v_keras.py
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

rng = np.random.default_rng(4515)
out_dir = os.path.dirname(os.path.abspath(__file__))

V, DIM, K = 500, 16, 16
E = rng.normal(size=(V, DIM)) / np.sqrt(DIM)
b = np.zeros(V)
h = rng.normal(size=DIM) / np.sqrt(DIM)
target = 42
neg = rng.choice(V, size=K, replace=False)
ids = np.concatenate(([target], neg))

logits_sample = E[ids] @ h + b[ids]
logits_full = E @ h + b

print("=== 手写 Dense ===")
print("抽样 logits 与完整 logits 对应行的最大偏差 = %.3e"
      % np.max(np.abs(logits_sample - logits_full[ids])))
z = logits_sample - logits_sample.max()
ps = np.exp(z) / np.exp(z).sum()
print("目标词固定在第 0 位，loss = -log p[0] = %.6f" % (-np.log(ps[0])))

# ---- 数值梯度 ----
def loss_and_grad(hh):
    zz = E[ids] @ hh + b[ids]
    zz = zz - zz.max()
    pp = np.exp(zz) / np.exp(zz).sum()
    return -np.log(pp[0]), E[ids].T @ (pp - np.eye(K + 1)[0])


_, g = loss_and_grad(h)
eps = 1e-6
num = np.zeros_like(h)
for i in range(DIM):
    hp, hm = h.copy(), h.copy()
    hp[i] += eps
    hm[i] -= eps
    num[i] = (loss_and_grad(hp)[0] - loss_and_grad(hm)[0]) / (2 * eps)
rel = np.linalg.norm(g - num) / np.linalg.norm(num)
print("梯度校验：最大相对误差 = %.3e，梯度范数 = %.6f" % (rel, np.linalg.norm(g)))

# ---- 降采样公式 ----
print("\n=== 降采样 ===")
t = 1e-5
for f in [0.05, 0.01, 0.002, 1e-4]:
    keep = min(1.0, (np.sqrt(f / t) + 1.0) * t / f)
    print("词频 f=%.4f：保留率 = %.4f，训练加速 = %.2f 倍" % (f, keep, 1 / keep))

# ---- 训练一个小 CBOW，检查抽样 softmax 能否复原目标 ----
CORPUS = [["广州", "深圳", "东莞"], ["广州", "白云山", "早茶"],
          ["足球", "篮球", "排球"], ["足球", "比赛", "球队"],
          ["芯片", "算法", "数据"], ["芯片", "电脑", "软件"]]
words = sorted({w for s in CORPUS for w in s})
IDX = {w: i for i, w in enumerate(words)}
V2, D2 = len(words), 8
r2 = np.random.default_rng(7)
E2 = r2.normal(scale=0.1, size=(V2, D2))
for ep in range(600):
    for s in CORPUS:
        ids2 = [IDX[w] for w in s]
        for pos in range(len(ids2)):
            ctx = [ids2[j] for j in range(len(ids2)) if j != pos]
            hh = np.mean(E2[ctx], axis=0)
            sel = r2.choice(V2, size=min(4, V2 - 1), replace=False)
            sel = np.array([i for i in sel if i != ids2[pos]] + [ids2[pos]])
            zz = E2[sel] @ hh
            pp = np.exp(zz - zz.max())
            pp /= pp.sum()
            e0 = np.zeros(len(sel))
            e0[-1] = 1.0
            grad = pp - e0
            E2[sel] -= 0.3 * np.outer(grad, hh)
            for j in ctx:
                E2[j] -= 0.3 * (E2[sel].T @ grad) / len(ctx)
acc = 0
for s in CORPUS:
    ids2 = [IDX[w] for w in s]
    for pos in range(len(ids2)):
        ctx = [ids2[j] for j in range(len(ids2)) if j != pos]
        hh = np.mean(E2[ctx], axis=0)
        acc += int(np.argmax(E2 @ hh) == ids2[pos])
print("\nCBOW 训练后，全词表 argmax 命中目标 = %d/%d（随机基线 %.4f）"
      % (acc, sum(len(s) for s in CORPUS), 1.0 / V2))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

ax = axes[0]
ax.bar(range(K + 1), ps, color=["#C44E52"] + ["#4C72B0"] * K)
ax.set_xlabel("抽样内位置（0 为目标词）")
ax.set_ylabel("softmax 概率")
ax.set_title("只在 $k+1$ 个标签上归一化")
ax.grid(alpha=0.3, axis="y")

ax = axes[1]
fs = np.logspace(-5, -1, 100)
keep = np.minimum(1.0, (np.sqrt(fs / t) + 1.0) * t / fs)
ax.semilogx(fs, keep, color="#55A868", lw=1.8)
ax.axhline(1.0, color="#999999", ls="--", lw=1)
ax.set_xlabel("词频 $f$")
ax.set_ylabel("保留率")
ax.set_title("高频词被降采样")
ax.grid(alpha=0.3, which="both")

ax = axes[2]
ax.bar(["抽样 Dense", "完整 Dense"], [K + 1, V], color=["#55A868", "#C44E52"])
ax.set_ylabel("每个样本的标签数")
ax.set_title("抽样 Dense 的代价与词表无关")
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_03_w2v_keras.png"), dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_03_w2v_keras.png")
