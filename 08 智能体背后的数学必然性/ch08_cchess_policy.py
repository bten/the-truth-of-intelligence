# -*- coding: utf-8 -*-
"""
用 GPT 下中国象棋：棋盘状态空间、合法着法投影与采样温度
参考：苏剑林《当GPT遇上中国象棋：写过文章解过题，要不再来下盘棋？》
      https://spaces.ac.cn/archives/7877

棋谱是文本，下棋是条件生成：
    P(a | s) = softmax_{a in A(s)} phi(s, a)
其中 A(s) 是当前局面的合法着法集合。文章的做法是先枚举 A(s)，
再用语言模型给每个着法打分并取 argmax——这等价于把概率投影到合法动作集：
    p(a|s) = exp(phi(s,a)) / sum_{a' in A(s)} exp(phi(s,a')),  a in A(s)
脚本核算：
  1) 棋盘状态空间与合法着法上界 111；
  2) 自由坐标串到合法动作的剪枝比例；
  3) 棋谱长度与上下文窗口；
  4) 打分噪声、候选数 K 与温度 tau 对选中最优着法的影响。
"""

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(20201111)

# ---------------- 1. 状态空间与动作空间 ----------------
squares = 90
free_pairs = squares * squares
legal_max = 111
parts = {"rook+cannon": 68, "pawn": 15, "horse": 16,
         "elephant": 6, "advisor": 4, "king": 2}
print("=== 棋盘与动作空间 ===")
print("棋盘格点：%d；自由坐标串 from-to：%d^2 = %d" % (squares, squares, free_pairs))
print("每步合法着法上界：%d = %s" % (legal_max, " + ".join(str(v) for v in parts.values())))
print("若在自由坐标串上均匀采样，合法概率 <= %d/%d = %.4f%%；非法 >= %.4f%%"
      % (legal_max, free_pairs, 100 * legal_max / free_pairs,
         100 * (1 - legal_max / free_pairs)))
print("朴素局面上界：每个格点 15 种状态（空 + 红 7 + 黑 7），15^90 ≈ 10^%.2f"
      % (90 * math.log10(15)))

# ---------------- 2. 棋谱长度 ----------------
print("\n=== 棋谱长度与 1024 token 上下文 ===")
for moves in [20, 50, 100, 200]:
    print("  %3d 步：ICCS 4 字符/步 = %4d 字符；2 个 id/步 = %4d token"
          % (moves, 4 * moves, 2 * moves))
print("1024 token 可容纳：2 id/步 -> %d 步；4 字符/步 -> %d 步" % (1024 // 2, 1024 // 4))

# ---------------- 3. 候选数 K、打分噪声与温度 ----------------
def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max())
    return e / e.sum()


def argmax_accuracy(K, sigma, reps=3000):
    hit = 0
    for _ in range(reps):
        u = rng.standard_normal(K)
        s = u + sigma * rng.standard_normal(K)
        if np.argmax(s) == np.argmax(u):
            hit += 1
    return hit / reps


Ks = [1, 5, 20, 50, 111]
print("\n=== 打分噪声下的 argmax 准确率（真值 u~N(0,1)）===")
print("  K | sigma=0.5 | sigma=1.0 | sigma=2.0")
acc = {}
for K in Ks:
    row = [argmax_accuracy(K, sg) for sg in [0.5, 1.0, 2.0]]
    acc[K] = row
    print("  %3d | %.4f | %.4f | %.4f" % (K, row[0], row[1], row[2]))


def temperature_stats(K, tau, sigma=1.0, reps=2000):
    pbest, eut = [], []
    for _ in range(reps):
        u = rng.standard_normal(K)
        s = u + sigma * rng.standard_normal(K)
        p = softmax(s / tau)
        pbest.append(p[np.argmax(u)])
        eut.append(float(p @ u))
    return float(np.mean(pbest)), float(np.mean(eut))


taus = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
K = 20
print("\n=== 温度 tau（K=%d, sigma=1.0）===" % K)
print("  tau  | P(选中最优) | E[真实效用]")
tstats = []
for tau in taus:
    pb, eu = temperature_stats(K, tau)
    tstats.append((pb, eu))
    print("  %.2f | %.4f | %.4f" % (tau, pb, eu))

# 合法投影：非法概率为 0
print("\n合法投影后 P(非法着法) = 0（枚举 A(s) 并在其内部归一化）")

# ---------------- 可视化 ----------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

for idx, sg in enumerate([0.5, 1.0, 2.0]):
    axes[0].plot(Ks, [acc[K][idx] for K in Ks], "o-", label=r"$\sigma=%.1f$" % sg)
axes[0].set_xscale("log")
axes[0].set_xlabel("number of legal moves K")
axes[0].set_ylabel("argmax accuracy")
axes[0].set_title("more candidates + noisier scores = worse move choice")
axes[0].grid(alpha=0.3, which="both")
axes[0].legend(fontsize=8)

pbest = [t[0] for t in tstats]
eut = [t[1] for t in tstats]
axes[1].semilogx(taus, pbest, "o-", color="#4c78a8", label="P(best)")
axes[1].axhline(1 / K, color="#4c78a8", ls=":", lw=1)
axes[1].set_xlabel(r"temperature $\tau$")
axes[1].set_ylabel("P(select the truly best move)")
axes[1].grid(alpha=0.3, which="both")
ax2 = axes[1].twinx()
ax2.semilogx(taus, eut, "s--", color="#c33", label="E[utility]")
ax2.set_ylabel("expected true utility", color="#c33")
ax2.tick_params(axis="y", colors="#c33")
lines1, labels1 = axes[1].get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
axes[1].legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="center right")
axes[1].set_title(r"$\tau\to0$: argmax; $\tau\to\infty$: uniform over $A(s)$")

plt.tight_layout()
plt.savefig("fig_08_08_cchess_policy.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_08_08_cchess_policy.png")
