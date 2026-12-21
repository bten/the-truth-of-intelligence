# -*- coding: utf-8 -*-
"""
从熵不变性看 Attention 的 Scale：lam = kappa log n / d 的由来
参考：苏剑林《从熵不变性看Attention的Scale操作》
      https://spaces.ac.cn/archives/8823

对 softmax(lam s)，熵为
  H = log n + log E[e^{lam s}] - lam E[e^{lam s} s] / E[e^{lam s}]。
若 s = q·k、|q| = |k| = sqrt(d)，则 s 的标准差为 sqrt(d)，于是
  H - log n = f(lam·sqrt(d))，小 lam·sqrt(d) 时 f ~ -(lam^2 d)/2。
要让 H 不随 n 增长，就必须让 lam·sqrt(d) 随 log n 增长——这正是
"熵不变性 scale" 的动机；原文用线性近似得到 lam = kappa log n / d，
kappa 再由 n = 512 处退化为标准 Attention 定出：kappa = sqrt(d)/log 512。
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
    plt.rcParams['mathtext.fontset'] = 'cm'
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(1)


def entropy(s, lam):
    x = lam * s
    x = x - x.max()
    p = np.exp(x)
    p /= p.sum()
    return -(p * np.log(p + 1e-300)).sum()


def logits(n, d, seed=0):
    r = np.random.default_rng(seed)
    q = r.standard_normal(d)
    return r.standard_normal((n, d)) @ q      # q·k 的标准差为 sqrt(d)


# ---------- 1. 加性结构：H - log n 只依赖 lam·sqrt(d) ----------
n0 = 512
print("=== H - log n = f(lam·sqrt(d)) 的坍缩（n=512）===")
check = []
for d in (64, 256):
    s = logits(n0, d, seed=3)
    for lam in (0.5 / np.sqrt(d), 1.0 / np.sqrt(d)):
        H = entropy(s, lam)
        t = lam * np.sqrt(d)
        check.append((d, t, H - np.log(n0), -0.5 * t ** 2))
        print("  d=%3d, t=%.2f：H-log n = %+.4f，-t^2/2 = %+.4f" % (d, t, H - np.log(n0), -0.5 * t ** 2))
dev = max(abs(c[2] - c[3]) for c in check)
print("  与 -t^2/2 的最大偏差：%.4f（t<=1 时的小 lam 展开，d=64 与 d=256 落在同一条曲线上）" % dev)

# ---------- 2. 锚定系数 kappa ----------
d = 64
kappa = np.sqrt(d) / np.log(512)
print("\n=== 锚定系数 ===")
print("  kappa = sqrt(d)/log 512 = %.4f" % kappa)
print("  n=512 时 lam_E = kappa*log(512)/d = %.4f，1/sqrt(d) = %.4f（二者相等）"
      % (kappa * np.log(512) / d, 1 / np.sqrt(d)))
print("  也可写成 lam_E = log_512(n) / sqrt(d)")

# ---------- 3. Attention-O 与 Attention-E 的熵 ----------
lengths = np.array([64, 128, 256, 512, 1024, 2048, 4096])
H_O, H_E = [], []
for n in lengths:
    s = logits(int(n), d, seed=11)
    H_O.append(entropy(s, 1 / np.sqrt(d)))
    H_E.append(entropy(s, kappa * np.log(n) / d))
H_O, H_E = np.array(H_O), np.array(H_E)
slope_O = np.polyfit(np.log(lengths), H_O, 1)[0]
slope_E = np.polyfit(np.log(lengths), H_E, 1)[0]

print("\n=== Attention-O vs Attention-E ===")
print("  O：H(64)=%.3f → H(4096)=%.3f，对 log n 的斜率 %.3f" % (H_O[0], H_O[-1], slope_O))
print("  E：H(64)=%.3f → H(4096)=%.3f，对 log n 的斜率 %.3f" % (H_E[0], H_E[-1], slope_E))
print("  n=4096 时 E 的熵比 O 低 %.3f——注意力更尖锐，这是外推更稳的直接原因"
      % (H_O[-1] - H_E[-1]))

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

ts = np.linspace(0.0, 2.2, 60)
axes[0].plot(ts, -0.5 * ts ** 2, "k-", lw=2, label="小 lam 展开 -t^2/2")
for dd, mk in ((64, "o"), (256, "s")):
    s = logits(n0, dd, seed=5)
    vals = [entropy(s, t / np.sqrt(dd)) - np.log(n0) for t in ts]
    axes[0].plot(ts, vals, mk, ms=3, label="d=%d 的数值" % dd)
axes[0].set_xlabel("t = lam · sqrt(d)")
axes[0].set_ylabel("H - log n")
axes[0].set_title("熵修正项只依赖 lam·sqrt(d)")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)
axes[0].set_ylim(-2.6, 0.2)

axes[1].semilogx(lengths, H_O, "o-", label="Attention-O：1/sqrt(d)（斜率 %.2f）" % slope_O)
axes[1].semilogx(lengths, H_E, "s-", label="Attention-E：log_512(n)/sqrt(d)（斜率 %.2f）" % slope_E)
axes[1].plot(lengths, np.log(lengths), "k:", label="log n")
axes[1].set_xlabel("序列长度 n")
axes[1].set_ylabel("注意力熵 (nat)")
axes[1].set_title("熵不变性 scale 让长序列的注意力更尖锐")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_07_05_entropy_scale_logn.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_05_entropy_scale_logn.png")
