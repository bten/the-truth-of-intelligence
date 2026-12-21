# -*- coding: utf-8 -*-
"""
全卷积网络（FCN）做中文分词：卷积 = n-gram，权值共享 = 平移不变性，
硬解码 = 把词典先验注入 Viterbi。
（苏剑林《【中文分词系列】6. 基于全卷积网络的中文分词》 https://spaces.ac.cn/archives/4195）

三件事在这个脚本里被数值化：

1. 三层 kernel=3、stride=1、padding=SAME 的卷积，感受野是 1+2L。
   "词"能有多长，取决于感受野能覆盖多长，而不是取决于核有多大。

2. 参数量与输入长度无关：同一组卷积核在整句上滑动。若按位置各自一套权重，
   参数量是 n 倍——平移不变性正是"权值共享"的数学来源。

3. 字标注 sbme 把标签空间从 4^n 压到 2^n：每个状态恰好有两条合法出边
   （s->{s,b}, b->{m,e}, m->{m,e}, e->{s,b}），所以合法路径数恰为 2^n。

运行：python ch02_wordseg_fcn.py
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

out_dir = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# 1. 感受野：RF_0 = 1, RF_{l+1} = RF_l + (k-1)
# ----------------------------------------------------------------------
K = 3
print("=== 感受野：三层 3-gram 卷积只能看到 7 个字 ===")
rf = [1]
for _ in range(6):
    rf.append(rf[-1] + (K - 1))
for L in range(7):
    print("L=%d 层：感受野 %d 字" % (L, rf[L]))
rf3 = rf[3]
print("三层之后的感受野 = %d，等价于一个 7-gram 窗口" % rf3)

# ----------------------------------------------------------------------
# 2. 参数量：共享 vs 按位置独立
# ----------------------------------------------------------------------
dims = [128, 128, 32, 4]          # 嵌入 128 -> 128 -> 32 -> 4 个标签
params = 0
for din, dout in zip(dims[:-1], dims[1:]):
    params += K * din * dout + dout
print("\n=== 参数量：与句子长度无关 ===")
print("三层卷积核与偏置合计 %d 个参数" % params)
seq_lens = np.array([8, 16, 32, 64, 128])
print("若按位置各用一套权重，n=%d 时需要 %d 个参数（%.0f 倍）"
      % (seq_lens[-1], seq_lens[-1] * params, seq_lens[-1]))

# ----------------------------------------------------------------------
# 3. 合法标注路径数：2^n vs 4^n
# ----------------------------------------------------------------------
allowed = {"s": "sb", "b": "me", "m": "me", "e": "sb"}


def count_paths(n):
    """dp[state] = 长度为 n 的合法路径数。"""
    dp = {k: 1 for k in allowed}      # 允许 s/b 开头
    dp.pop("m"), dp.pop("e")          # 首字只能是 s 或 b
    dp = {"s": 1, "b": 1, "m": 0, "e": 0}
    for _ in range(n - 1):
        nd = {k: 0 for k in allowed}
        for src, outs in allowed.items():
            for dst in outs:
                nd[dst] += dp[src]
        dp = nd
    return sum(dp.values())


print("\n=== 字标注的约束强度 ===")
for n in [4, 8, 12, 20]:
    valid = count_paths(n)
    print("n=%2d：合法路径 %8d / 4^n=%12d，比例 %.3e"
          % (n, valid, 4 ** n, valid / 4.0 ** n))
print("每多一个字，约束就把路径空间再砍掉一半：合法数恰为 2^n")

# ----------------------------------------------------------------------
# 4. 硬解码：词典 boost 如何翻转 Viterbi 最优路径
# ----------------------------------------------------------------------
sentence = "科学空间挺好"
assert len(sentence) == 6
tags = "sbme"
# 每个位置的模型对数概率（未加词典先验），构造为"倾向全切成单字"
logp = np.array([
    [-0.05, -1.20, -6.0, -6.0],   # 科
    [-0.10, -6.00, -1.10, -6.0],  # 学
    [-0.08, -6.00, -1.30, -6.0],  # 空
    [-0.12, -6.00, -6.00, -1.05], # 间
    [-0.20, -1.50, -6.00, -6.0],  # 挺
    [-0.15, -6.00, -6.00, -6.0],  # 好
])

trans = {"ss": 0.0, "sb": 0.0, "bm": 0.0, "be": 0.0,
         "mm": 0.0, "me": 0.0, "es": 0.0, "eb": 0.0}


def viterbi(nodes):
    paths = {"s": nodes[0][0], "b": nodes[0][1]}
    for t in range(1, len(nodes)):
        new = {}
        for dst in range(4):
            best, best_s = -np.inf, None
            for src in range(4):
                key = tags[src] + tags[dst]
                if key not in trans:
                    continue
                for p, sc in paths.items():
                    if p[-1] != tags[src]:
                        continue
                    v = sc + nodes[t][dst] + trans[key]
                    if v > best:
                        best, best_s = v, p + tags[dst]
            if best_s is not None:
                new[best_s] = best
        paths = new
    best_path = max(paths, key=paths.get)
    return best_path, paths[best_path]


def path_score(path):
    s = sum(logp[t, tags.index(path[t])] for t in range(len(path)))
    s += sum(trans.get(path[t - 1] + path[t], -np.inf) for t in range(1, len(path)))
    return s


base_all_s = path_score("ssssss")
base_bmme = path_score("bmmess")
print("\n=== 硬解码：词典把先验加进标签概率 ===")
print("无词典：全单字 %+.4f，'科学空间'整词 %+.4f，差 %.4f"
      % (base_all_s, base_bmme, base_all_s - base_bmme))

boost = np.log(10.0)
logp2 = logp.copy()
for pos, tg in zip(range(4), "bmme"):
    logp2[pos, tags.index(tg)] += boost
logp = logp2
boost_all_s = path_score("ssssss")
boost_bmme = path_score("bmmess")
print("加词典(×10)：全单字 %+.4f，'科学空间'整词 %+.4f，差 %.4f"
      % (boost_all_s, boost_bmme, boost_bmme - boost_all_s))
bp, bs = viterbi(logp)
print("Viterbi 最优路径：%s（得分 %+.4f）" % (bp, bs))
words = [sentence[0]]
for i in range(1, len(sentence)):
    if bp[i] in "sb":
        words.append(sentence[i])
    else:
        words[-1] += sentence[i]
print("切分结果：%s" % "/".join(words))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))

ax = axes[0]
Ls = np.arange(0, 7)
ax.plot(Ls, rf, "o-", color="#2b6cb0")
ax.axhline(7, ls="--", color="#c53030", lw=1)
ax.annotate("L=3 -> 7 字", (3, 7), textcoords="offset points", xytext=(8, -14),
            color="#c53030")
ax.set_xlabel("卷积层数 $L$")
ax.set_ylabel("感受野（字）")
ax.set_title("核大小固定，感受野随层数线性增长")
ax.grid(alpha=0.25)

ax = axes[1]
ax.semilogy(seq_lens, np.full_like(seq_lens, params, dtype=float), "o-",
            color="#2b6cb0", label="权值共享（常数）")
ax.semilogy(seq_lens, seq_lens * params, "s-", color="#c53030",
            label="按位置独立")
ax.set_xlabel("句子长度 $n$")
ax.set_ylabel("参数量")
ax.set_title("平移不变 $\\Rightarrow$ 参数与 $n$ 无关")
ax.legend(fontsize=8)
ax.grid(alpha=0.25, which="both")

ax = axes[2]
ns = np.arange(2, 21)
ax.semilogy(ns, 2.0 ** ns, "o-", color="#2b6cb0", label="$2^n$ 合法路径")
ax.semilogy(ns, 4.0 ** ns, "s-", color="#c53030", label="$4^n$ 全部标签")
ax.set_xlabel("句长 $n$")
ax.set_ylabel("路径数")
ax.set_title("sbme 约束把标签空间每字减半")
ax.legend(fontsize=8)
ax.grid(alpha=0.25, which="both")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_07_02_wordseg_fcn.png"), dpi=150,
            bbox_inches="tight")
plt.close()
print("\n图已保存：fig_07_02_wordseg_fcn.png")
