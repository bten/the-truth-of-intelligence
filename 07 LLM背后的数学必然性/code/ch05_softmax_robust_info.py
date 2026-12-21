# -*- coding: utf-8 -*-
"""
注意力的两点有趣性质：对独立噪声的鲁棒性，以及 Softmax 的信息量视角
参考：苏剑林《注意力和Softmax的两点有趣发现：鲁棒性和信息量》
      https://spaces.ac.cn/archives/9593

四个数值事实：
  1) 给 score 加独立同分布噪声后，注意力输出几乎不变，权重总变差随 1/sqrt(n) 衰减；
  2) 噪声在分子分母中同时出现，期望上相互抵消，这是鲁棒性的来源；
  3) Softmax 熵的上界是 log n，下界随温度下降而远离上界；
  4) 在“一半取 1、其余取 -1”之外，最优排列给出 log n - 0.4745 的最小熵。

运行：python ch05_softmax_robust_info.py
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


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def entropy(p):
    return -(p * np.log(p + 1e-300)).sum()


# ---------- 1. 噪声鲁棒性 ----------
print("=== score 加独立噪声后，注意力权重的总变差（各 200 次平均，sigma=0.5）===")
for n in (10, 100, 1000, 10000):
    tv, err = [], []
    for _ in range(200):
        s = rng.standard_normal(n)
        V = rng.standard_normal((n, 8))
        p = softmax(s)
        pn = softmax(s + 0.5 * rng.standard_normal(n))
        tv.append(0.5 * np.abs(p - pn).sum())
        err.append(np.linalg.norm(p @ V - pn @ V) / (np.linalg.norm(V) / np.sqrt(n)))
    print("n = %5d: 总变差 = %.5f, 输出相对误差 = %.5f, 1/sqrt(n) = %.5f"
          % (n, np.mean(tv), np.mean(err), 1 / np.sqrt(n)))

print("\n=== 固定 n=1000，噪声强度对总变差的影响 ===")
for sig in (0.1, 0.25, 0.5, 1.0, 2.0):
    tv = []
    for _ in range(200):
        s = rng.standard_normal(1000)
        tv.append(0.5 * np.abs(softmax(s) - softmax(s + sig * rng.standard_normal(1000))).sum())
    print("sigma = %.2f: 总变差 = %.5f" % (sig, np.mean(tv)))

# ---------- 2. 信息量：熵的上下界 ----------
print("\n=== 余弦 score 的温度与熵（n=1000, d=128，log n = %.4f）===" % np.log(1000))
U = rng.standard_normal((1000, 128))
W = rng.standard_normal((1000, 128))
cos = (U * W).sum(1) / np.linalg.norm(U, axis=1) / np.linalg.norm(W, axis=1)
for tau in (2.0, 1.0, 0.5, 0.2, 0.1, 0.03, 0.01):
    H = entropy(softmax(cos / tau))
    print("tau = %.2f: H = %.4f, log n - H = %.4f" % (tau, H, np.log(1000) - H))

# 两水平排列下的最小熵：t 比例的项取 -1，其余取 1
print("\n=== 两水平排列 log n - H 的最大值（数值扫描 t）===")


def gap_two_level(t, n=1000):
    D = t * np.exp(-1) + (1 - t) * np.exp(1)
    a, b = np.exp(-1) / D, np.exp(1) / D
    return t * a * np.log(a) + (1 - t) * b * np.log(b)


ts = np.linspace(1e-6, 1 - 1e-6, 200001)
gaps = np.array([gap_two_level(t) for t in ts])
i = gaps.argmax()
print("t = %.7f 时取得最大值：log n - H = %.7f" % (ts[i], gaps[i]))
print("t = 0.5（一半取 -1、一半取 1）时：log n - H = %.7f" % gap_two_level(0.5))

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ns = np.array([10, 30, 100, 300, 1000, 3000, 10000])
out_err = []
for n in ns:
    vals = []
    for _ in range(60):
        s = rng.standard_normal(n)
        V = rng.standard_normal((n, 8))
        p, pn = softmax(s), softmax(s + 0.5 * rng.standard_normal(n))
        vals.append(np.linalg.norm(p @ V - pn @ V) / (np.linalg.norm(V) / np.sqrt(n)))
    out_err.append(np.mean(vals))
axes[0].loglog(ns, out_err, "o-", label="实测输出相对误差")
axes[0].loglog(ns, 0.7 / np.sqrt(ns), "r--", label="c / sqrt(n)")
axes[0].set_xlabel("序列长度 n")
axes[0].set_ylabel("注意力输出的相对误差")
axes[0].set_title("噪声扰动在输出端被平均掉")
axes[0].grid(alpha=0.3, which="both")
axes[0].legend()

taus = np.logspace(-2, 1, 60)
Hs = [entropy(softmax(cos / t)) for t in taus]
axes[1].semilogx(taus, Hs, "b-", lw=2, label="熵 H(tau)")
axes[1].axhline(np.log(1000), color="gray", ls=":", label="上界 log n")
axes[1].axhline(np.log(1000) - 0.4745, color="r", ls="--", label="下界 log n - 0.4745")
axes[1].set_xlabel("温度 tau")
axes[1].set_ylabel("Softmax 的信息熵")
axes[1].set_title("温度决定可榨取的信息量")
axes[1].grid(alpha=0.3)
axes[1].legend()

from matplotlib.ticker import FuncFormatter, NullFormatter
for ax in axes:
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
    ax.yaxis.set_minor_formatter(NullFormatter())

plt.tight_layout()
plt.savefig("fig_07_05_softmax_robust_info.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_05_softmax_robust_info.png")
