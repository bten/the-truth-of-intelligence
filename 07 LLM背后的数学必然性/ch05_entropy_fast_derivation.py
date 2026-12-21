# -*- coding: utf-8 -*-
"""
熵不变性 Softmax 的快速推导：两步近似各自在什么区间成立
参考：苏剑林《熵不变性Softmax的一个快速推导》
      https://spaces.ac.cn/archives/9034

推导链条（n 个 logits s_1..s_n）：
  H = log n + log(mean e^{lam s}) - lam * <s>_p
    ~ log n + lam*s_mean - lam*s_max = log n - lam*(s_max - s_mean)
第 2 步用"softmax 侧重 max"，第 3 步用"先平均后指数"（平均场）。
脚本分别标定两步的误差，并验证"熵随 log n 增长、必须用随 n 增大的 lam 抵消"。
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter, NullFormatter

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['mathtext.fontset'] = 'cm'
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)


def probs(s, lam):
    x = lam * s
    x = x - x.max()
    p = np.exp(x)
    return p / p.sum()


def entropy(s, lam):
    p = probs(s, lam)
    return -(p * np.log(p + 1e-300)).sum()


def logits(n, d, spike=0.25, seed=0):
    """一个高度为 spike*d 的主峰 + 幅值 0.5 的噪声"""
    r = np.random.default_rng(seed)
    s = 0.5 * r.standard_normal(n)
    s[0] = spike * d
    return s


d, n0 = 64, 512
s = logits(n0, d)
lam = 0.1
p = probs(s, lam)
H = -(p * np.log(p)).sum()

# ---------- 1. 恒等式与两步近似的误差 ----------
H_ident = np.log(n0) + np.log(np.mean(np.exp(lam * s))) - lam * np.dot(p, s)
print("=== 恒等式 H = log n + log(mean e^{lam s}) - lam <s>_p ===")
print("  直接算熵 %.10f，恒等式右端 %.10f，偏差 %.2e" % (H, H_ident, abs(H - H_ident)))

print("\n=== 第 2 步：先平均后指数（lam=0.1）===")
for spike in (0.0, 0.05, 0.25):
    ss = logits(n0, d, spike=spike)
    err = abs(np.log(np.mean(np.exp(lam * ss))) - lam * ss.mean())
    print("  主峰高度 %5.1f：log mean e^{lam s} = %8.4f，lam*s_mean = %6.4f，误差 %8.4f"
          % (spike * d, np.log(np.mean(np.exp(lam * ss))), lam * ss.mean(), err))

print("\n=== 第 3 步：softmax 侧重 max（主峰 16）===")
for lam2 in (0.05, 0.1, 0.2, 0.4, 0.8):
    pp = probs(s, lam2)
    print("  lam=%.2f：<s>_p = %7.4f，s_max = %.1f，差距 %7.4f（lam*(差距) = %.2f）"
          % (lam2, np.dot(pp, s), s.max(), s.max() - np.dot(pp, s), lam2 * (s.max() - np.dot(pp, s))))

# ---------- 2. 熵随长度的增长与所需的 lam* ----------
lengths = np.array([64, 128, 256, 512, 1024, 2048, 4096])
H_fixed = np.array([entropy(logits(int(n), d, seed=1), 1 / np.sqrt(d)) for n in lengths])
slope = np.polyfit(np.log(lengths), H_fixed, 1)[0]

lam_fine = np.linspace(1e-4, 1.0, 8000)
H_target = entropy(logits(64, d, seed=1), 1 / np.sqrt(d))
lam_star = []
for n in lengths:
    sn = logits(int(n), d, seed=1)
    Hn = np.array([entropy(sn, x) for x in lam_fine])
    lam_star.append(lam_fine[np.argmin(np.abs(Hn - H_target))])
lam_star = np.array(lam_star)
exp_star = np.polyfit(np.log(lengths), np.log(lam_star), 1)[0]

print("\n=== 熵随 log n 增长，必须用增长的 lam 抵消 ===")
print("  固定 lam=1/sqrt(d)：H(64)=%.3f，H(4096)=%.3f，对 log n 的斜率 %.3f"
      % (H_fixed[0], H_fixed[-1], slope))
print("  保持熵不变所需的 lam*：%.4f → %.4f，幂律指数 %.2f"
      % (lam_star[0], lam_star[-1], exp_star))
print("  lam*·d / log n：%.2f ~ %.2f（同量级，与 lam ∝ log n/d 的量纲一致）"
      % ((lam_star * d / np.log(lengths)).min(), (lam_star * d / np.log(lengths)).max()))

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

lams = np.linspace(0.02, 0.5, 120)
err_meanfield, err_max = [], []
for x in lams:
    err_meanfield.append(abs(np.log(np.mean(np.exp(x * s))) - x * s.mean()))
    err_max.append(abs(x * (s.max() - np.dot(probs(s, x), s))))
axes[0].semilogy(lams, err_meanfield, label="第 2 步误差 |log mean e^{lam s} - lam s_mean|")
axes[0].semilogy(lams, err_max, "--", label="第 3 步误差 lam|s_max - <s>_p|")
axes[0].set_xlabel("缩放因子 lam")
axes[0].set_ylabel("近似误差 (nat)")
axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
axes[0].yaxis.set_minor_formatter(NullFormatter())
axes[0].set_title("两步近似各自的反向依赖")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3, which="both")

axes[1].loglog(lengths, lam_star / lam_star[0], "o-", label="lam*(n) / lam*(64)")
axes[1].loglog(lengths, lengths / lengths[0], "k:", label="斜率 1：lam 正比于 n")
axes[1].loglog(lengths, np.log(lengths) / np.log(lengths[0]), "r--", label="log n")
axes[1].set_xlabel("序列长度 n")
axes[1].set_ylabel("相对所需的缩放因子")
axes[1].set_title("lam* 随 n 单调增长（幂律指数 %.2f）" % exp_star)
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig("fig_07_05_entropy_fast_derivation.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_05_entropy_fast_derivation.png")
