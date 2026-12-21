# -*- coding: utf-8 -*-
"""
SimBERTv2 / RoFormer-Sim：检索与生成共享一个编码器的联合训练

参考：苏剑林《SimBERTv2来了！融合检索和生成的RoFormer-Sim模型》
      https://spaces.ac.cn/archives/8454

联合损失（本脚本的简化版）：
    L = L_ret + lambda * L_sim + mu * L_gen
其中
    L_ret : 有监督对比损失（同一语义类为正例，batch 内其余为负例）
    L_sim : 蒸馏损失  lambda/N^2 * sum_ij (cos(z_i,z_j) - cos(t_i,t_j))^2
    L_gen : 生成/重构锚定  mu * mean ||z_i - z_i^gen||^2

关键现象：疑问句与陈述句混在一个 batch 里时，很多负例可以只靠"句式"
区分，模型于是把容量放到 style 维度上，语义检索能力反而下降；加入
L_sim（把语义教师的两两余弦结构蒸馏过来）可以把语义几何拉回来。

运行：python ch03_simbert_v2.py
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

rng = np.random.default_rng(10)
out_dir = os.path.dirname(os.path.abspath(__file__))

C, d_sem, d, R_LAT = 8, 4, 6, 4      # 编码器只有 4 维：语义与句式争夺容量
mu_c = rng.normal(size=(C, d_sem)) * 1.4
d_style = d - d_sem

def make_data(n):
    cls = rng.integers(0, C, size=n)
    # 训练数据里句式与类别完全绑定：混句式 batch 中，一半负例仅靠 style 就能排除
    style = cls % 2
    sem = mu_c[cls] + 0.5 * rng.normal(size=(n, d_sem))
    x = np.concatenate([sem, np.eye(2)[style]], axis=1)
    return x, cls, style

Xtr, Ctr, Str = make_data(4000)
Xte, Cte, Ste = make_data(512)
Xte[:, d_sem:] = np.array([1.0, 0.0])          # 测试集统一为 style=0
sem_te = Xte[:, :d_sem]

def norm(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)

def retrieval_acc(enc):
    z = norm(Xte @ enc)
    sim = z @ z.T
    np.fill_diagonal(sim, -1e9)
    nn = sim.argmax(1)
    return (Cte[nn] == Cte).mean()

def contrastive_grad(z, cls, tau=0.1):
    """有监督对比损失对 z 的梯度"""
    sim = z @ z.T
    np.fill_diagonal(sim, -1e9)
    E = np.exp(sim / tau)
    np.fill_diagonal(E, 0.0)
    pos = (cls[:, None] == cls[None, :]).astype(float)
    np.fill_diagonal(pos, 0.0)
    Spos = (E * pos).sum(1, keepdims=True) + 1e-12
    loss = -np.log(Spos[:, 0] / E.sum(1)).mean()
    # dL_i/ds_ik
    P = E / E.sum(1, keepdims=True)
    G = (P / tau) * (1.0 - pos / Spos)               # 对角为 0
    np.fill_diagonal(G, 0.0)
    dz = G @ z + G.T @ z
    return loss, dz

def sim_grad(z, t, lam):
    cz = z @ z.T
    ct = t @ t.T
    n = z.shape[0]
    R = cz - ct
    np.fill_diagonal(R, 0.0)
    loss = lam * (R ** 2).sum() / (n * n)
    M = 2.0 * lam * R / (n * n)
    return loss, M @ z

def gen_grad(z, zg, mu):
    loss = mu * ((z - zg) ** 2).sum() / z.shape[0]
    return loss, 2.0 * mu * (z - zg) / z.shape[0]

def normalize_back(dz, a):
    """z = a/||a||，把 dL/dz 传回 dL/da"""
    nrm = np.linalg.norm(a, axis=1, keepdims=True)
    z = a / (nrm + 1e-12)
    return (dz - (dz * z).sum(1, keepdims=True) * z) / (nrm + 1e-12)

# 固定的生成目标与语义教师
Wg = rng.normal(size=(d, R_LAT)) / np.sqrt(d)
ZG = norm(Xtr @ Wg)

def train(lam, steps=400, lr=0.02, B=32):
    A = np.eye(d, R_LAT) * 0.7
    m = np.zeros_like(A); v = np.zeros_like(A)
    accs = []
    for t in range(1, steps + 1):
        idx = rng.choice(len(Xtr), size=B, replace=False)
        xb, cb = Xtr[idx], Ctr[idx]
        a = xb @ A
        z = norm(a)
        l_ret, dz_ret = contrastive_grad(z, cb)
        ct = norm(xb[:, :d_sem])
        l_sim, dz_sim = sim_grad(z, ct, lam) if lam > 0 else (0.0, 0.0)
        l_gen, dz_gen = gen_grad(z, ZG[idx], 0.05)
        dz = dz_ret + dz_sim + dz_gen
        da = normalize_back(dz, a)
        gA = xb.T @ da / B
        m = 0.9 * m + 0.1 * gA
        v = 0.999 * v + 0.001 * gA ** 2
        mh = m / (1 - 0.9 ** t); vh = v / (1 - 0.999 ** t)
        A -= lr * mh / (np.sqrt(vh) + 1e-8)
        if t % 25 == 0:
            accs.append(retrieval_acc(A))
    return A, accs

steps = 500
A0, acc0 = train(0.0, steps=steps)
A1, acc1 = train(100.0, steps=steps)
# 语义教师（只用前 d_sem 维）在同一测试集上的上限
zt = norm(sem_te)
simt = zt @ zt.T
np.fill_diagonal(simt, -1e9)
teacher_acc = (Cte[simt.argmax(1)] == Cte).mean()
print("=== 语义检索准确率（测试集统一为 style=0）===")
print("语义教师（上限参考）  ：%.4f" % teacher_acc)
print("仅检索损失        ：初始 %.4f -> 最终 %.4f" % (acc0[0], acc0[-1]))
print("检索 + 蒸馏(lambda=100)：初始 %.4f -> 最终 %.4f" % (acc1[0], acc1[-1]))
print("最终提升 = %.2f 个百分点" % (100 * (acc1[-1] - acc0[-1])))

def style_weight(A):
    return np.linalg.norm(A[d_sem:, :]), np.linalg.norm(A[:d_sem, :])
s0, m0 = style_weight(A0)
s1, m1 = style_weight(A1)
print("编码器权重：仅检索 style %.3f / 语义 %.3f；加蒸馏 style %.3f / 语义 %.3f"
      % (s0, m0, s1, m1))

# 联合损失的数值：蒸馏项在"几何已对齐"时趋近 0
z = norm(Xte[:64] @ A1)
t = norm(Xte[:64, :d_sem])
R = z @ z.T - t @ t.T
print("加蒸馏后两两余弦结构残差 ||cos(z)-cos(t)||_F / N = %.4f"
      % (np.linalg.norm(R) / len(R)))

# ----------------------------------------------------------------------
# 绘图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
xs = np.arange(25, steps + 1, 25)
axes[0].plot(xs, acc0, "o-", label="仅 L_ret", color="#8c8c8c")
axes[0].plot(xs, acc1, "s-", label="L_ret + λL_sim + μL_gen", color="#2b6cb0")
axes[0].set_xlabel("训练步数")
axes[0].set_ylabel("语义检索准确率")
axes[0].set_title("混句式 batch 让检索退化，蒸馏把语义几何拉回")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

axes[1].bar(["仅检索\nstyle", "仅检索\n语义", "加蒸馏\nstyle", "加蒸馏\n语义"],
            [s0, m0, s1, m1], color=["#c53030", "#2f855a", "#c53030", "#2f855a"],
            alpha=0.7)
axes[1].set_ylabel("编码器权重范数")
axes[1].set_title("模型把容量放在 style 还是语义上")
axes[1].grid(alpha=0.3, axis="y")

plt.tight_layout()
fig_path = os.path.join(out_dir, "fig_07_03_simbert_v2.png")
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_03_simbert_v2.png")
