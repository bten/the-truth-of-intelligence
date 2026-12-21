# -*- coding: utf-8 -*-
"""
更好的新词发现：把"凝固度"从 2-gram 推广到 n-gram，用几何阈值 5^{k-1}
配合回溯，去掉"各项目"式的伪词。
（苏剑林《【中文分词系列】8. 更好的新词发现算法》 https://spaces.ac.cn/archives/4256）

核心量是每个候选串 w 的内部凝固度：

    kappa(w) = min_{1<=i<|w|} N * c(w) / ( c(w[:i]) * c(w[i:]) )

它是 exp(最小点互信息)。因为 E[kappa]=1（独立假设下），阈值必须随长度放大，
原文取 t_k = 5^{k-1}：5, 25, 125。脚本核验三件事：

1. 独立字符下 kappa 的均值确实是 1，而右尾随 k 变厚 -> 需要长度相关阈值；
2. "各项目"式的重叠伪词：两项都高凝固，合成串却很低，靠回溯剔除；
3. 2-gram-only 与 3/4-gram+回溯在合成语料上的精确率/召回率对比。

运行：python ch02_new_word_discovery.py
"""

import os
import math
from collections import Counter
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

rng = np.random.default_rng(4256)
out_dir = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 合成语料：字母表上的"词"，词与词直接拼接
# ----------------------------------------------------------------------
WORDS = {
    "AB": 0.060,   # 真词（各项）
    "BC": 0.060,   # 真词（项目），与 AB 重叠
    "A":  0.040,   # 单字（各），与 BC 拼出 "ABC"
    "DE": 0.070,   # 真词
    "FGH": 0.008,  # 真词（三字，低频 -> 高凝固度）
    "IJKL": 0.003, # 真词（四字）
    "XC": 0.050,   # 提供 C 在词尾 -> 跨词 "CD"
    "DY": 0.050,   # 提供 D 在词首
    "MN": 0.080, "OP": 0.080, "QR": 0.060, "ST": 0.060, "UV": 0.060,
    "WZ": 0.050, "HK": 0.040, "PT": 0.040, "TG": 0.030,
}
REAL = {w for w in WORDS if len(w) >= 2}
wlist = list(WORDS)
wprob = np.array([WORDS[w] for w in wlist])
wprob = wprob / wprob.sum()

N_WORDS = 120000
idx = rng.choice(len(wlist), size=N_WORDS, p=wprob)
text = "".join(wlist[i] for i in idx)
N = len(text)
print("=== 合成语料 ===")
print("拼出 %d 个词，总字数 N=%d" % (N_WORDS, N))

MAXN = 4
cnt = {k: Counter(text[i:i + k] for i in range(N - k + 1)) for k in range(1, MAXN + 1)}


def kappa(w):
    """内部凝固度（最小切分上的 exp(PMI)）。"""
    k = len(w)
    if k == 1:
        return float("inf")
    best = float("inf")
    for i in range(1, k):
        left, right = w[:i], w[i:]
        cl = cnt[len(left)].get(left, 0)
        cr = cnt[len(right)].get(right, 0)
        cw = cnt[k].get(w, 0)
        if cw == 0 or cl == 0 or cr == 0:
            return 0.0
        best = min(best, N * cw / (cl * cr))
    return best


# ----------------------------------------------------------------------
# 1. 独立假设下 E[kappa] = 1，右尾随长度变厚
# ----------------------------------------------------------------------
print("\n=== 独立字符下的零分布：E[kappa]=1，尾部随 k 变厚 ===")
alpha = 20
Nsyn = 2000000
sim = [chr(97 + v) for v in rng.integers(0, alpha, size=Nsyn)]
cs_all = {k: Counter("".join(sim[i:i + k]) for i in range(Nsyn - k + 1))
          for k in [1, 2, 3, 4]}
qs = {}
for k in [2, 3, 4]:
    vals = []
    for w, c in cs_all[k].items():
        if c < 5:
            continue
        best = min(Nsyn * c / (cs_all[i][w[:i]] * cs_all[k - i][w[i:]])
                   for i in range(1, k))
        vals.append(best)
    vals = np.array(vals)
    qs[k] = (vals.mean(), np.quantile(vals, 0.99), np.quantile(vals, 0.999))
    print("k=%d：均值 %.4f，q99 %.3f，q99.9 %.3f，阈值 5^{k-1}=%d"
          % (k, qs[k][0], qs[k][1], qs[k][2], 5 ** (k - 1)))

# ----------------------------------------------------------------------
# 2. 凝固度与回溯：重叠伪词
# ----------------------------------------------------------------------
print("\n=== 重叠伪词：AB、BC 很结实，ABC 不结实 ===")
for w in ["AB", "BC", "ABC", "CD", "DE", "FGH", "IJKL"]:
    print("%-5s count=%7d  kappa=%10.3f" % (w, cnt[len(w)].get(w, 0), kappa(w)))

THR = {2: 5.0, 3: 25.0, 4: 125.0}
G = {k: {w for w, c in cnt[k].items() if c >= 20 and kappa(w) > THR[k]}
     for k in [2, 3, 4]}
print("G2/G3/G4 规模：%d / %d / %d" % (len(G[2]), len(G[3]), len(G[4])))

# 第二步：用 G 做粗糙切分（有片段命中就不切）
def cut(s):
    r = np.zeros(max(len(s) - 1, 0), dtype=int)
    for i in range(len(s) - 1):
        for j in range(2, MAXN + 1):
            if s[i:i + j] in G[j]:
                r[i:i + j - 1] += 1
    words = [s[0]]
    for i in range(1, len(s)):
        if r[i - 1] > 0:
            words[-1] += s[i]
        else:
            words.append(s[i])
    return words


# 第三步：回溯
def is_real(s):
    if len(s) >= 3:
        for i in range(3, MAXN + 1):
            for j in range(len(s) - i + 1):
                if s[j:j + i] not in G[i]:
                    return False
        return True
    if len(s) == 2:
        return s in G[2]
    return True


seg_cnt = Counter()
for st in range(0, N, 4000):          # 分块切分，避免一次性处理整段
    for w in cut(text[st:st + 4000]):
        seg_cnt[w] += 1
seg_cnt = {w: c for w, c in seg_cnt.items() if c >= 20 and len(w) >= 2}
final = {w for w in seg_cnt if is_real(w)}
print("第二步产物 %d 个，回溯后 %d 个" % (len(seg_cnt), len(final)))

# 2-gram-only 基线：候选的所有相邻 bigram 都高凝固
base = set()
for k in [2, 3, 4]:
    for w, c in cnt[k].items():
        if c < 20:
            continue
        if all(w[i:i + 2] in G[2] for i in range(k - 1)):
            base.add(w)


def prf(cand):
    tp = len(cand & REAL)
    p = tp / max(len(cand), 1)
    r = tp / len(REAL)
    return p, r


p_base, r_base = prf(base)
p_new, r_new = prf(final)
print("\n=== 精确率 / 召回率（对 %d 个真词）===" % len(REAL))
print("2-gram only       ：P=%.3f R=%.3f，候选 %d 个" % (p_base, r_base, len(base)))
print("3/4-gram + 回溯   ：P=%.3f R=%.3f，候选 %d 个" % (p_new, r_new, len(final)))
print("漏掉的真词：%s" % sorted(REAL - final))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))

ax = axes[0]
names = ["AB", "BC", "ABC", "CD", "DE", "FGH", "IJKL"]
ks = [kappa(w) for w in names]
colors = ["#2b6cb0" if w in REAL else "#c53030" for w in names]
ax.bar(range(len(names)), [math.log10(max(v, 1e-3)) for v in ks], color=colors)
for i, (w, v) in enumerate(zip(names, ks)):
    ax.text(i, math.log10(max(v, 1e-3)) + 0.05, "%.2f" % v, ha="center", fontsize=8)
ax.axhline(math.log10(5), ls="--", color="gray", lw=1)
ax.axhline(math.log10(25), ls=":", color="gray", lw=1)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names)
ax.set_ylabel("$\\log_{10}\\kappa(w)$")
ax.set_title("真词（蓝）与伪词（红）的凝固度")
ax.grid(alpha=0.25, axis="y")

ax = axes[1]
tri = ["AB", "BC", "ABC"]
tri_k = [kappa(w) for w in tri]
bars = ax.bar(range(3), [math.log10(v) for v in tri_k],
              color=["#2b6cb0", "#2b6cb0", "#c53030"])
ax.axhline(math.log10(25), ls="--", color="#c53030", lw=1)
ax.text(2.3, math.log10(25), "G3 阈值 25", color="#c53030", fontsize=8, va="bottom")
for i, v in enumerate(tri_k):
    ax.text(i, math.log10(v) + 0.05, "%.1f" % v, ha="center", fontsize=9)
ax.set_xticks(range(3))
ax.set_xticklabels(["AB", "BC", "ABC"])
ax.set_ylabel("$\\log_{10}\\kappa$")
ax.set_title("两项都结实，合成串仍被回溯剔除")
ax.grid(alpha=0.25, axis="y")

ax = axes[2]
ks_ = [2, 3, 4]
means = [qs[k][0] for k in ks_]
q99 = [qs[k][1] for k in ks_]
ax.plot(ks_, means, "o-", color="#2b6cb0", label="独立零分布均值")
ax.plot(ks_, q99, "s-", color="#dd6b20", label="q99")
ax.plot(ks_, [THR[k] for k in ks_], "^-", color="#c53030",
        label="阈值 $5^{k-1}$")
ax.set_xticks(ks_)
ax.set_xlabel("n-gram 长度 $k$")
ax.set_ylabel("$\\kappa$")
ax.set_title("阈值必须随长度放大")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_02_new_word_discovery.png"),
            dpi=150, bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_02_new_word_discovery.png")
