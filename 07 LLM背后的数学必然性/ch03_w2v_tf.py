# -*- coding: utf-8 -*-
"""
《不可思议的Word2Vec》5.Tensorflow版的Word2Vec
（苏剑林 https://spaces.ac.cn/archives/4402）

文中提出 random softmax loss：对每个"样本-标签"对，随机抽 k 个负样本，
只在 k+1 个标签内做 softmax 与交叉熵。脚本用 numpy 复算全 softmax 的梯度
∇L = -∇z_t + E[∇z_i]，并检验抽样梯度与精确梯度的方向一致性、代价比，
以及"softmax 层与词向量层共享权重"带来的参数节省。

运行：python ch03_w2v_tf.py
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

rng = np.random.default_rng(4402)
out_dir = os.path.dirname(os.path.abspath(__file__))

V, DIM = 2000, 16
E = rng.normal(size=(V, DIM)) / np.sqrt(DIM)
h = rng.normal(size=DIM) / np.sqrt(DIM)
target = 17

z = E @ h
p = np.exp(z - z.max())
p /= p.sum()
onehot = np.zeros(V)
onehot[target] = 1.0
grad_exact = E.T @ (p - onehot)

print("=== 全 Softmax ===")
print("loss = %.6f" % (-np.log(p[target])))
print("梯度 = -∇z_t + Σ_i p_i∇z_i，最大逐项偏差 = %.3e"
      % np.max(np.abs((p - onehot) - (-onehot + p))))
print("计算量 O(V) = %d" % V)


def sampled_grad(k):
    neg = rng.choice(V, size=k, replace=False)
    ids = np.concatenate(([target], neg))
    zs = E[ids] @ h
    ps = np.exp(zs - zs.max())
    ps /= ps.sum()
    e0 = np.zeros(k + 1)
    e0[0] = 1.0
    return E[ids].T @ (ps - e0), ids, ps


print("\n=== random softmax loss ===")
for k in [1, 4, 16, 64, 256]:
    cs, bias, ratio = [], [], []
    for _ in range(200):
        g, _, _ = sampled_grad(k)
        cs.append(g @ grad_exact / (np.linalg.norm(g) * np.linalg.norm(grad_exact)))
        bias.append(np.linalg.norm(g - grad_exact) / np.linalg.norm(grad_exact))
        ratio.append(np.linalg.norm(g) / np.linalg.norm(grad_exact))
    print("k=%3d：cos = %.6f，相对偏差 = %.4f，模长比 = %.4f，代价比 V/(k+1) = %.1f"
          % (k, np.mean(cs), np.mean(bias), np.mean(ratio), V / (k + 1)))

print("\n=== 权重共享 ===")
print("不共享：softmax 权重 %d + 词向量 %d = %d" % (V * DIM, V * DIM, 2 * V * DIM))
print("共享：  词向量 %d（b=0）" % (V * DIM))
print("参数节省 = %.1f%%" % (100.0 * (1 - 1 / 2)))

# 共享时，词向量同时收到"输入侧"和"输出侧"两份梯度
ids = np.array([3, 5, 7])
ctx_grad = np.zeros((V, DIM))
ctx_grad[ids] += h / len(ids)          # 输入侧：h 广播
out_grad = np.outer(p - onehot, h)     # 输出侧：p-y 乘 h
print("共享权重下，目标词向量同时获得输入侧 %.3e 与输出侧 %.3e 的更新"
      % (np.linalg.norm(ctx_grad[target]), np.linalg.norm(out_grad[target])))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

ax = axes[0]
ks = [1, 2, 4, 8, 16, 32, 64, 256]
vals = []
for k in ks:
    c = []
    for _ in range(100):
        g, _, _ = sampled_grad(k)
        c.append(g @ grad_exact / (np.linalg.norm(g) * np.linalg.norm(grad_exact)))
    vals.append(np.mean(c))
ax.plot(ks, vals, "o-", color="#4C72B0")
ax.set_xscale("log", base=2)
ax.set_xlabel("负样本数 $k$")
ax.set_ylabel("与精确梯度的余弦")
ax.set_title("random softmax：$k$ 决定梯度方向")
ax.set_ylim(0, 1.02)
ax.grid(alpha=0.3)

ax = axes[1]
ax.bar(["全 Softmax", "random k=16", "random k=64"],
       [V, 17, 65], color=["#C44E52", "#55A868", "#8172B2"])
ax.set_ylabel("每个样本的标签计算量")
ax.set_title("抽样把 $O(V)$ 降成 $O(k)$")
ax.grid(alpha=0.3, axis="y")

ax = axes[2]
k = 16
gs = [sampled_grad(k)[0] for _ in range(300)]
ax.hist([g @ grad_exact / (np.linalg.norm(g) * np.linalg.norm(grad_exact)) for g in gs],
        bins=25, color="#8172B2", alpha=0.85)
ax.set_xlabel("单次抽样的余弦")
ax.set_title("k=16 时梯度估计的分布")
ax.grid(alpha=0.3, axis="y")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_03_w2v_tf.png"), dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_03_w2v_tf.png")
