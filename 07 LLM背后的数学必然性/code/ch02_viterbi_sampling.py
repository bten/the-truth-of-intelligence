# -*- coding: utf-8 -*-
"""
随机分词浅探：从 Viterbi Decoding 到 Viterbi Sampling
参考：苏剑林《随机分词浅探：从Viterbi Decoding到Viterbi Sampling》
      https://spaces.ac.cn/archives/9768

四个数值事实：
  1) Viterbi Decoding 保留 argmax 路径，复杂度与候选 token 数成正比；
  2) 把“比较”换成 sigmoid(alpha*(s_new - s_old)) 的随机判据，即可随机分词；
  3) alpha -> 0 时采样趋于均匀，alpha 增大时最优路径的频率趋近 1；
  4) 枚举全部切分方案的代价随长度指数增长，而 DP 只扫描 O(L*m) 个候选。

运行：python ch02_viterbi_sampling.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['mathtext.fontset'] = 'dejavusans'
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)

# 玩具词典：token -> 概率
lexicon = {"watching": 0.20, "watch": 0.40, "ing": 0.30, "wat": 0.15,
           "ching": 0.10, "w": 0.50, "atching": 0.05}
word = "watching"


def all_paths(text, vocab):
    """枚举全部切分方案（朴素递归，仅用于小规模对照）"""
    if not text:
        return [[]]
    out = []
    for i in range(1, len(text) + 1):
        piece = text[:i]
        if piece in vocab:
            for rest in all_paths(text[i:], vocab):
                out.append([piece] + rest)
    return out


paths = all_paths(word, lexicon)
scores = np.array([sum(np.log(lexicon[t]) for t in p) for p in paths])
best_idx = int(scores.argmax())
best = paths[best_idx]
print("=== 全部切分方案（%d 种）===" % len(paths))
for p, s in zip(paths, scores):
    print("%-22s 得分 = %.4f" % ("+".join(p), s))
print("Viterbi 最优路径：%s" % "+".join(best))


# ---------- Viterbi Sampling（逐候选二选一） ----------
def viterbi_sample(scores, alpha):
    chosen = 0
    for i in range(1, len(scores)):
        p = 1.0 / (1.0 + np.exp(-alpha * (scores[i] - scores[chosen])))
        if rng.random() < p:
            chosen = i
    return chosen


print("\n=== sigmoid 随机判据下的采样统计（20000 次）===")
for alpha in (0.0, 0.2, 0.5, 1.0, 3.0, 10.0):
    cnt = np.zeros(len(paths))
    for _ in range(20000):
        cnt[viterbi_sample(scores, alpha)] += 1
    freq = cnt / cnt.sum()
    H = -(freq * np.log(freq + 1e-300)).sum()
    print("alpha = %5.1f：最优路径频率 = %.4f，熵 = %.4f" % (alpha, freq[best_idx], H))

# ---------- 复杂度：枚举 vs 动态规划 ----------
print("\n=== 切分方案数 vs DP 扫描量（最大 token 长度 m=6）===")
m = 6
for L in (12, 18, 24, 30, 36, 48):
    ways = [0] * (L + 1)
    ways[0] = 1
    for i in range(1, L + 1):
        ways[i] = sum(ways[i - j] for j in range(1, min(i, m) + 1))
    print("L = %2d: 方案数 = %12d, DP 候选数 ≈ L*m = %3d, 比值 = %.1e"
          % (L, ways[L], L * m, ways[L] / (L * m)))

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
alphas = np.array([0.0, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0])
pbest, ents = [], []
for a in alphas:
    cnt = np.zeros(len(paths))
    for _ in range(20000):
        cnt[viterbi_sample(scores, a)] += 1
    f = cnt / cnt.sum()
    pbest.append(f[best_idx])
    ents.append(-(f * np.log(f + 1e-300)).sum())
axes[0].plot(alphas, pbest, "o-", label="最优路径频率")
axes[0].plot(alphas, ents / np.log(len(paths)), "s--", label="归一化熵 H/log K")
axes[0].set_xlabel("alpha")
axes[0].set_ylabel("取值")
axes[0].set_title("alpha 控制确定性与多样性")
axes[0].grid(alpha=0.3)
axes[0].legend()

Ls = np.arange(6, 49, 2)
ratio = []
for L in Ls:
    ways = [0] * (L + 1)
    ways[0] = 1
    for i in range(1, L + 1):
        ways[i] = sum(ways[i - j] for j in range(1, min(i, m) + 1))
    ratio.append(ways[L] / (L * m))
axes[1].semilogy(Ls, ratio, "o-")
axes[1].set_xlabel("字节串长度 L")
axes[1].set_ylabel("方案数 / DP 候选数")
axes[1].set_title("枚举全部方案的成本指数增长")
axes[1].grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_07_02_viterbi_sampling.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_02_viterbi_sampling.png")
