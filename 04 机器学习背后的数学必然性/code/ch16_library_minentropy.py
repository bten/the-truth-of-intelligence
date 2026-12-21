# -*- coding: utf-8 -*-
"""图书馆排架 = 最小熵：软最大似然、层次聚类与词向量的同一个目标。

对应小节：16.8 前沿进展：图书馆的排架为什么是最小熵

借书成本 S = sum_{i,j} p(i,j)[||v_i|| + ||v_i-v_j||] 中的第一项只决定
"热门书离入口多近"，第二项决定"哪些书放在一起"。把第二项换成概率化的
    f(v_i,v_j) = -log softmax_j exp(-||v_i-v_j||^2)
并固定图书馆面积（每本书的坐标模长固定），S 的聚类部分就是
    -sum p(i,j) log q(j|i) = H(p) + KL(p||q)，
即"排架最省力"与"最大似然"是同一个优化问题；第一项则由重排不等式
唯一决定为"越热门越靠近入口"。

运行：python ch16_library_minentropy.py
"""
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

rng = np.random.default_rng(20181202)

# ---------------- 1. 构造"借书记录" ----------------
G = 4                      # 每类 4 本
C = 3                      # 3 个类别
N = G * C
genre = np.repeat(np.arange(C), G)

# 热门程度：越靠前的书越热门（Zipf 型），并让类别之间略有差异
pop = 1.0 / (np.arange(N) + 1.0)
pop[G:2 * G] *= 0.75
pop[2 * G:] *= 0.55
p_i = pop / pop.sum()

# 借了 i 之后再借 j：0.78 概率同类，0.22 概率按全局热度
P = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        if i == j:
            continue
        P[i, j] = 0.78 if genre[i] == genre[j] else 0.22 * p_i[j]
    P[i] /= P[i].sum()
Pij = p_i[:, None] * P
H_cond = -np.sum(Pij[P > 0] * np.log(P[P > 0]))

# ---------------- 2. 目标函数与梯度（固定模长，只优化聚类项） ----------------
def cost_and_grad(V):
    diff = V[:, None, :] - V[None, :, :]
    d2 = np.sum(diff ** 2, axis=2)
    logits = -d2
    np.fill_diagonal(logits, -np.inf)
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    e[np.arange(N), np.arange(N)] = 0.0
    q = e / e.sum(axis=1, keepdims=True)
    ce = -np.sum(Pij * np.log(q + 1e-300))
    coef = p_i[:, None] * (q - Pij)
    grad = -2.0 * np.einsum("ij,ijk->ik", coef, diff)
    grad += 2.0 * np.einsum("ij,ijk->jk", coef, diff)
    return ce, grad

def train(V, steps=15000, lr=0.02):
    hist = []
    for _ in range(steps):
        ce, g = cost_and_grad(V)
        hist.append(ce)
        V = V - lr * g
        V /= np.linalg.norm(V, axis=1, keepdims=True)   # 图书馆面积固定
    ce, g = cost_and_grad(V)
    return V, np.array(hist), ce

V0 = rng.normal(size=(N, 2))
V0 /= np.linalg.norm(V0, axis=1, keepdims=True)
ce0, _ = cost_and_grad(V0)
V, hist, ce1 = train(V0)

def sep_ratio(V):
    D = np.sqrt(np.sum((V[:, None, :] - V[None, :, :]) ** 2, axis=2))
    same = genre[:, None] == genre[None, :]
    np.fill_diagonal(same, False)
    return D[same].mean(), D[~same].mean()

w0, c0 = sep_ratio(V0)
w1, c1 = sep_ratio(V)

# ---------------- 3. 入口项：重排不等式 ----------------
order = np.argsort(-p_i)                    # 热门在前
x_opt = np.arange(N, dtype=float)           # 热门放在最靠近入口的格子
cost_opt = np.sum(p_i[order] * x_opt)
cost_worst = np.sum(p_i[order] * x_opt[::-1])
rand_costs = []
for _ in range(4000):
    perm = rng.permutation(N)
    rand_costs.append(np.sum(p_i * perm))
cost_rand = float(np.mean(rand_costs))
pos_of_item = np.empty(N)
pos_of_item[order] = np.arange(N)
hot_rank = np.argsort(np.argsort(-p_i))           # 0 表示最热门
spearman_pos = np.corrcoef(hot_rank, pos_of_item)[0, 1]

print("=== 图书馆排架：最小成本 = 最大似然 ===")
print("条件熵 H(p(j|i)) = %.6f nat" % H_cond)
print("初始交叉熵 %.6f，最终 %.6f，KL(p||q) = %.6f" % (ce0, ce1, ce1 - H_cond))
print("同类/异类平均距离：初始 %.4f/%.4f（比 %.4f），最终 %.4f/%.4f（比 %.4f）"
      % (w0, c0, w0 / c0, w1, c1, w1 / c1))
print("入口项：最优 %.6f，随机平均 %.6f，最差 %.6f（最优/最差 = %.4f）"
      % (cost_opt, cost_rand, cost_worst, cost_opt / cost_worst))
print("最优排架中热度排名与位置的 Spearman 相关 = %.1f" % spearman_pos)
print("均匀猜书交叉熵 = %.6f nat（log(N-1) = %.6f）" % (np.log(N - 1), np.log(N - 1)))

# ---------------- 4. 作图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
ax.plot(hist, lw=1.6)
ax.axhline(H_cond, ls="--", color="gray", label="条件熵 $H(p(j|i))$")
ax.set_xlabel("迭代步数")
ax.set_ylabel("聚类成本（nat）")
ax.set_title("交叉熵下降到熵所给的下界附近")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
colors = ["#4c72b0", "#dd8452", "#55a868"]
for g in range(C):
    ax.scatter(V[genre == g, 0], V[genre == g, 1], s=70, color=colors[g], label="类别 %d" % (g + 1))
    ax.scatter(V0[genre == g, 0], V0[genre == g, 1], s=25, color=colors[g], alpha=0.35, marker="x")
ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, color="gray", ls=":"))
ax.set_aspect("equal")
ax.set_xlabel("$v_1$")
ax.set_ylabel("$v_2$")
ax.set_title("固定面积下，同类自动聚在一起")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[2]
ax.bar(np.arange(N), p_i[order] / p_i.max(), alpha=0.6, label="相对借阅频率")
ax2 = ax.twinx()
ax2.plot(np.arange(N), x_opt, "o-", color="#c44e52", label="最优书架位置")
ax2.set_ylabel("书架位置（离入口的格子数）")
ax.set_xlabel("书（按热门程度排序）")
ax.set_ylabel("相对借阅频率")
ax.set_title("重排不等式：越热门越靠近入口")
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_04_16_library_minentropy.png", dpi=150)
print("图已保存：fig_04_16_library_minentropy.png")
