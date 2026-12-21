# -*- coding: utf-8 -*-
"""
专业领域词汇的无监督挖掘：跨语料对比 + 语义传递闭包
score = 后验平滑频率比；z 分数检验对数几率比的稳定性；
衰减阈值 s_d=s0+(1-s0)(1-e^{-a d}) 限制语义漂移。
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
rng = np.random.RandomState(11)

# ---------------- 跨语料词频对比 ----------------
n_dom, n_gen, n_share = 20, 20, 40
V = n_dom + n_gen + n_share
base = rng.lognormal(0.0, 1.5, V)
boost = np.ones(V)
boost[:n_dom] = 1.2
boost[n_dom:n_dom + n_gen] = 1 / 1.2
pD = base * boost
pD /= pD.sum()
pG = base / boost
pG /= pG.sum()

ND, NG = 4000, 1500
wD = rng.multinomial(ND, pD)
wG = rng.multinomial(NG, pG)
total = wD + wG
is_dom = np.zeros(V, dtype=bool)
is_dom[:n_dom] = True

# 文章中的后验平滑比
alpha0 = wD.sum() / total.sum()
score_smooth = (wD + total.mean() * alpha0) / (total + total.mean())
score_raw = (wD + 1.0) / (wG + 1.0)
logit = np.log((wD + 0.5) / (ND - wD + 0.5)) - np.log((wG + 0.5) / (NG - wG + 0.5))
score_logodds = logit
pmi = np.log((wD / ND + 1e-12) / (wG / NG + 1e-12))


def precision_at(s, k):
    idx = np.argsort(-s)[:k]
    return is_dom[idx].mean()


print("=== 跨语料对比 (V=%d, 领域词=%d, ND=%d, NG=%d) ===" % (V, n_dom, ND, NG))
for name, s in [("raw ratio", score_raw), ("smoothed", score_smooth),
                ("log-odds", score_logodds), ("PMI", pmi)]:
    print("precision@5 %-10s = %.4f   precision@10 = %.4f" %
          (name, precision_at(s, 5), precision_at(s, 10)))
print("rank corr(smoothed, log-odds) = %.6f" % np.corrcoef(score_smooth, score_logodds)[0, 1])
print("zero counts: wG==0 的词 %d 个, wD==0 的词 %d 个" %
      (np.sum(wG == 0), np.sum(wD == 0)))
print("max raw ratio = %.6f, max smoothed = %.6f, smoothed range = [%.6f, %.6f]" %
      (score_raw.max(), score_smooth.max(), score_smooth.min(), score_smooth.max()))

# 半批稳定性：把通用语料分成两半，比较排名
g1 = rng.multinomial(NG // 2, pG)
g2 = rng.multinomial(NG - NG // 2, pG)


def rank(x):
    return np.argsort(np.argsort(x))


def score_on(g, kind):
    t = wD + g
    if kind == "raw":
        return (wD + 1.0) / (g + 1.0)
    if kind == "smooth":
        return (wD + t.mean() * alpha0) / (t + t.mean())
    return np.log((wD + 0.5) / (ND - wD + 0.5)) - np.log((g + 0.5) / (NG / 2 - g + 0.5))


print("半批排名相关 (Spearman):", end=" ")
for kind in ("raw", "smooth", "logodds"):
    s1, s2 = score_on(g1, kind), score_on(g2, kind)
    print("%s=%.4f" % (kind, np.corrcoef(rank(s1), rank(s2))[0, 1]), end="  ")
print()

# 对数几率比的方差稳定：构造同频率的零假设词
m = 4000
Nnull = 20000
p0 = 10 ** rng.uniform(-4, -2, m)
cD = rng.binomial(Nnull, p0)
cG = rng.binomial(Nnull, p0)
z = (np.log((cD + 0.5) / (Nnull - cD + 0.5)) - np.log((cG + 0.5) / (Nnull - cG + 0.5))) / \
    np.sqrt(1 / (cD + 0.5) + 1 / (cG + 0.5) + 1 / (Nnull - cD + 0.5) + 1 / (Nnull - cG + 0.5))
print()
print("=== 对数几率比的方差稳定 (m=%d 个零假设词) ===" % m)
print("z 的均值 %.6f, 标准差 %.6f, P(|z|>2) = %.4f" %
      (z.mean(), z.std(), np.mean(np.abs(z) > 2)))

# ---------------- 语义传递闭包 ----------------
G, per = 12, 5
delta = 0.35
angles = []
for gidx in range(G):
    center = gidx * delta
    angles.extend(center + rng.uniform(-0.015, 0.015, per))
angles = np.array(angles)
vecs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
words = np.arange(len(angles))

# 图：相似度高于当前阈值的边
def closure(alpha, s0=0.6, max_sim=1.0):
    seed = 0
    seen = {seed}
    frontier = [(seed, 0)]
    max_hop = 0
    while frontier:
        nxt = []
        for i, d in frontier:
            thr = s0 + (max_sim - s0) * (1 - np.exp(-alpha * d))
            sims = vecs @ vecs[i]
            for j in np.where(sims >= thr)[0]:
                if j not in seen:
                    seen.add(int(j))
                    nxt.append((int(j), d + 1))
                    max_hop = max(max_hop, d + 1)
        frontier = nxt
    idx = np.array(sorted(seen))
    cos_seed = float(np.mean(vecs[idx] @ vecs[seed]))
    ang_dist = float(np.max(np.abs(np.angle(vecs[idx, 0] + 1j * vecs[idx, 1]) -
                                   np.angle(vecs[seed, 0] + 1j * vecs[seed, 1]))))
    return idx, max_hop, cos_seed, ang_dist


print()
print("=== 传递闭包的衰减阈值 ===")
rows = []
for a in (0.0, 0.35, 0.5, 1.0):
    idx, hop, cs, ad = closure(a)
    rows.append((a, len(idx), hop, cs, ad))
    print("alpha=%.2f  size=%2d/%d  max_hop=%2d  mean cos(seed)=%+.4f  max angle=%.4f" %
          (a, len(idx), len(angles), hop, cs, ad))

# ---------------- 画图 ----------------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))

ax = axes[0]
ax.scatter(wD[~is_dom], wG[~is_dom], s=16, c="C0", alpha=0.6, label="共享/一般词")
ax.scatter(wD[is_dom], wG[is_dom], s=28, c="C1", alpha=0.9, label="领域词")
ax.set_xscale("symlog"); ax.set_yscale("symlog")
ax.set_xlabel("领域语料词频"); ax.set_ylabel("通用语料词频")
ax.set_title("领域词在对角线上方"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1]
ax.scatter(score_logodds[~is_dom], score_smooth[~is_dom], s=16, c="C0", alpha=0.6, label="共享/一般词")
ax.scatter(score_logodds[is_dom], score_smooth[is_dom], s=28, c="C1", alpha=0.9, label="领域词")
ax.set_xlabel("log-odds"); ax.set_ylabel("后验平滑比")
ax.set_title("两种对比指标的排序"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[2]
ax.scatter(vecs[:, 0], vecs[:, 1], s=12, c="lightgray", label="全部词")
for k, (a, col) in enumerate([(0.0, "C0"), (0.35, "C1"), (0.5, "C2"), (1.0, "C3")]):
    idx, hop, cs, ad = closure(a)
    rr = 1.06 + 0.05 * k
    ax.plot(rr * vecs[idx, 0], rr * vecs[idx, 1], color=col, lw=2.5, alpha=0.8,
            label="alpha=%.2f (%d 词)" % (a, len(idx)))
ax.scatter([1], [0], marker="*", s=180, color="red", zorder=5, label="种子")
ax.set_aspect("equal"); ax.set_xlabel("语义方向 1"); ax.set_ylabel("语义方向 2")
ax.set_title("衰减阈值限制语义漂移"); ax.legend(fontsize=7); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_07_03_domain_vocab.png", dpi=150)
print("saved fig_07_03_domain_vocab.png")
