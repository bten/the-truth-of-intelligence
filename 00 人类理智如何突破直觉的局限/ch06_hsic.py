# -*- coding: utf-8 -*-
"""
HSIC：独立性就是核协方差算子的 Hilbert-Schmidt 范数为零
（苏剑林《HSIC简介：一个有意思的判断相关性的思路》 https://spaces.ac.cn/archives/6910）

对特征映射 phi(x), psi(y)，跨协方差算子 C_xy 的 HS 范数平方为
    HSIC(X,Y) = ||C_xy||_HS^2
              = E[k(x,x') l(y,y')] + E[k(x,x')] E[l(y,y')]
                - 2 E[k(x,x') l(y,y')]，
有限样本的 V 统计量为 Tr(K J L J) / n^2，无偏版把 n^2 换成 (n-1)^2。
本脚本核验：HSIC=0 判独立、非线性相关也能测到、置换检验的 p 值、零假设下的 1/n 尺度。

运行：python ch06_hsic.py
"""

import os
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FormatStrFormatter

logging.getLogger("matplotlib").setLevel(logging.ERROR)
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "dejavusans"
try:
    fm.fontManager.addfont("C:/Windows/Fonts/simhei.ttf")
    plt.rcParams["font.sans-serif"] = ["SimHei"]
except Exception:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

rng = np.random.default_rng(6910)
out_dir = os.path.dirname(os.path.abspath(__file__))


def rbf(x, sigma=1.0):
    d = x[:, None] - x[None, :]
    return np.exp(-d ** 2 / (2.0 * sigma ** 2))


def hsic_v(Kx, Ky):
    """有偏 V 统计量；用 Tr(KxKy)=sum(Kx*Ky) 避免 O(n^3) 矩阵乘。"""
    n = Kx.shape[0]
    mx, my = Kx.mean(), Ky.mean()
    cross_mean = Kx.sum(axis=1).dot(Ky.sum(axis=1)) / n ** 2
    h = Kx.ravel().dot(Ky.ravel()) / n ** 2 + mx * my - 2 * cross_mean / n
    return h * n ** 2 / (n - 1) ** 2


def hsic_trace(Kx, Ky):
    """Tr(Kx J Ky J)/(n-1)^2，J=I-11^T/n；用中心化后的逐元素内积避免 O(n^3)。"""
    n = Kx.shape[0]
    Kxc = Kx - Kx.mean(axis=1, keepdims=True) - Kx.mean(axis=0, keepdims=True) + Kx.mean()
    Kyc = Ky - Ky.mean(axis=1, keepdims=True) - Ky.mean(axis=0, keepdims=True) + Ky.mean()
    return np.sum(Kxc * Kyc) / (n - 1) ** 2


print("=== 独立 vs 相关 ===")
n = 1000
x = rng.normal(size=n)
y_ind = rng.normal(size=n)
y_dep = x + 0.1 * rng.normal(size=n)
h_ind = hsic_v(rbf(x), rbf(y_ind))
h_dep = hsic_v(rbf(x), rbf(y_dep))
print("独立：HSIC = %.6f" % h_ind)
print("相关：HSIC = %.6f（倍数 %.1f）" % (h_dep, h_dep / h_ind))
print("V 统计与迹公式的差 = %.3e" % abs(h_dep - hsic_trace(rbf(x), rbf(y_dep))))

print("\n=== 噪声扫描：HSIC 随噪声单调下降 ===")
for s in [0.1, 0.3, 1.0, 3.0]:
    yy = x + s * rng.normal(size=n)
    print("sigma_noise=%.1f：HSIC=%.6f，Pearson=%.6f"
          % (s, hsic_v(rbf(x), rbf(yy)), np.corrcoef(x, yy)[0, 1]))

print("\n=== 非线性相关：Pearson 看不到，HSIC 看得到 ===")
y_nl = x ** 2 + 0.3 * rng.normal(size=n)
print("y=x^2：Pearson=%.6f，HSIC=%.6f" % (np.corrcoef(x, y_nl)[0, 1], hsic_v(rbf(x), rbf(y_nl))))

print("\n=== 置换检验：H0 下打乱 y 不改变分布 ===")
B = 99
Kx = rbf(x)
for name, yy in [("独立", y_ind), ("相关", y_dep)]:
    Ky = rbf(yy)
    obs = hsic_v(Kx, Ky)
    null = np.empty(B)
    for b in range(B):
        perm = rng.permutation(n)
        null[b] = hsic_v(Kx, Ky[np.ix_(perm, perm)])
    p = (1 + np.sum(null >= obs)) / (1 + B)
    print("%s：观测=%.6f，零分布均值=%.6f，p=%.4f" % (name, obs, null.mean(), p))

print("\n=== 零假设下的尺度：HSIC ~ O(1/n) ===")
for nn in [50, 100, 200, 400]:
    vals = []
    for _ in range(20):
        xx = rng.normal(size=nn)
        yy = rng.normal(size=nn)
        vals.append(hsic_v(rbf(xx), rbf(yy)))
    print("n=%3d：均值=%.6f，n*均值=%.4f" % (nn, np.mean(vals), nn * np.mean(vals)))

print("\n=== 核宽度的敏感性（相关样本） ===")
for s in [0.5, 1.0, 2.0]:
    print("sigma=%.1f：HSIC=%.6f" % (s, hsic_v(rbf(x, s), rbf(y_dep, s))))

# ----------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

ax = axes[0]
ax.scatter(x[:300], y_ind[:300], s=8, alpha=0.5, color="#4C72B0", label="独立")
ax.scatter(x[:300], y_dep[:300], s=8, alpha=0.5, color="#C44E52", label="相关")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
ax.set_title("两种样本：肉眼与 HSIC 一致")
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
sigmas = [0.1, 0.3, 1.0, 3.0]
vals = []
for s in sigmas:
    yy = x + s * rng.normal(size=n)
    vals.append(hsic_v(rbf(x), rbf(yy)))
ax.plot(sigmas, vals, "o-", color="#4C72B0")
ax.set_xscale("log")
ax.set_xlabel("噪声标准差")
ax.set_ylabel("HSIC")
ax.set_title("HSIC 随噪声单调下降")
ax.grid(alpha=0.3, which="both")

ax = axes[2]
ns = [50, 100, 200, 400]
means = []
for nn in ns:
    vv = []
    for _ in range(50):
        xx = rng.normal(size=nn)
        yy = rng.normal(size=nn)
        vv.append(hsic_v(rbf(xx), rbf(yy)))
    means.append(np.mean(vv))
ax.plot(ns, means, "o-", color="#55A868", label="零假设均值")
ax.plot(ns, np.array(ns, dtype=float) ** -1 * ns[0] * means[0], "--", color="gray", label="1/n 参考")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("样本数 n")
ax.set_ylabel("HSIC")
ax.set_title("零假设下 HSIC 按 1/n 收缩")
ax.legend()
ax.grid(alpha=0.3, which="both")

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_00_06_hsic.png"), dpi=150)
print("\n图已保存：fig_00_06_hsic.png")
