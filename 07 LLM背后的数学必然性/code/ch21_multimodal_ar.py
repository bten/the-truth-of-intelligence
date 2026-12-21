"""第21章 21.2：自回归——把图像与文本放进同一个概率链

实验内容：
1. 平方误差 = 高斯负对数似然；双纹理图像块上单高斯预测的似然损失；
2. 链式分解的排序不变性（全上下文）与截断上下文下的排序敏感性；
3. 渐进加噪让条件分布逼近高斯，从而让平方误差重新合法。
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


def get_chinese_font():
    for name in ["SimHei", "Microsoft YaHei", "SimSun", "Noto Sans CJK SC"]:
        try:
            fp = fm.FontProperties(family=name)
            path = fm.findfont(fp)
            if path and os.path.exists(path):
                return fp
        except Exception:
            continue
    for path in ["C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/msyh.ttc"]:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(family="DejaVu Sans")


font = get_chinese_font()
plt.rcParams["font.sans-serif"] = [font.get_name(), "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["axes.unicode_minus"] = False
_trapz = getattr(np, "trapezoid", None)
if _trapz is None:
    _trapz = np.trapz
rng = np.random.default_rng(1)


def normal_pdf(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


# ---------- 1. 双纹理图像块的似然：MSE（单高斯） vs 混合模型 ----------
mu1, mu2, sd = -2.0, 2.0, 0.8
values = np.concatenate([rng.normal(mu1, sd, 200000),
                         rng.normal(mu2, sd, 200000)])
single_sd = np.sqrt(sd ** 2 + 4.0)          # 均值 0，方差 = 4 + 0.64
nll_single = -np.mean(np.log(normal_pdf(values, 0.0, single_sd)))
nll_mixture = -np.mean(np.log(0.5 * normal_pdf(values, mu1, sd) +
                              0.5 * normal_pdf(values, mu2, sd)))
gap = nll_single - nll_mixture
print(f"每个像素 NLL：MSE/单高斯 {nll_single:.4f} vs 双组分 {nll_mixture:.4f} nats，"
      f"差 {gap:.4f} nats；16 像素 patch 差 {16 * gap:.2f} nats")

# ---------- 2. 链式分解：全上下文排序不变，截断上下文排序敏感 ----------
n_side = 4
coords = np.array([(r, c) for r in range(n_side) for c in range(n_side)], float)
ell_row, ell_col = 1.0, 2.0
dx = coords[:, None, 0] - coords[None, :, 0]
dy = coords[:, None, 1] - coords[None, :, 1]
Sigma = np.exp(-0.5 * ((dx / ell_row) ** 2 + (dy / ell_col) ** 2)) + 1e-6 * np.eye(n_side ** 2)
d = Sigma.shape[0]

pos = {(r, c): r * n_side + c for r in range(n_side) for c in range(n_side)}
row_major = [pos[(r, c)] for r in range(n_side) for c in range(n_side)]
col_major = [pos[(r, c)] for c in range(n_side) for r in range(n_side)]

spiral = []
top, bottom, left, right = 0, n_side - 1, 0, n_side - 1
while top <= bottom and left <= right:
    for c in range(left, right + 1):
        spiral.append(pos[(top, c)])
    for r in range(top + 1, bottom + 1):
        spiral.append(pos[(r, right)])
    if top < bottom:
        for c in range(right - 1, left - 1, -1):
            spiral.append(pos[(bottom, c)])
    if left < right:
        for r in range(bottom - 1, top, -1):
            spiral.append(pos[(r, left)])
    top, bottom, left, right = top + 1, bottom - 1, left + 1, right - 1


def nll_full_context(order):
    """精确链式分解：任一顺序都应等于联合熵。"""
    perm = Sigma[np.ix_(order, order)]
    L = np.linalg.cholesky(perm)
    return 0.5 * np.sum(np.log(2 * np.pi * L.diagonal() ** 2) + 1.0)


def nll_lag1(order):
    """容量受限：每个像素只看扫描顺序中的前一个像素。"""
    total = 0.5 * (np.log(2 * np.pi * Sigma[order[0], order[0]]) + 1.0)
    for prev, cur in zip(order[:-1], order[1:]):
        var = Sigma[cur, cur] - Sigma[prev, cur] ** 2 / Sigma[prev, prev]
        total += 0.5 * (np.log(2 * np.pi * var) + 1.0)
    return total


nll_exact = [nll_full_context(o) for o in (row_major, col_major, spiral)]
print(f"全上下文链式分解的联合熵 {nll_exact[0]:.10f} nats；"
      f"三种排序最大差 {max(nll_exact) - min(nll_exact):.2e}")
nll_trunc = [nll_lag1(o) / d for o in (row_major, col_major, spiral)]
print(f"截断一阶上下文（每像素 NLL）：行优先 {nll_trunc[0]:.4f}，"
      f"列优先 {nll_trunc[1]:.4f}，螺旋 {nll_trunc[2]:.4f} nats")
print(f"列优先比行优先高 {nll_trunc[1] - nll_trunc[0]:.4f} nats/像素，"
      f"1024 个 patch 相差 {1024 * 16 * (nll_trunc[1] - nll_trunc[0]):.0f} nats")

# ---------- 3. 渐进加噪：KL(真实带噪分布 || 最佳单高斯) ----------
x_grid = np.linspace(-14, 14, 6001)
sigmas = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0])
kl_noise = []
for s in sigmas:
    var = sd ** 2 + s ** 2
    q = 0.5 * normal_pdf(x_grid, mu1, np.sqrt(var)) + 0.5 * normal_pdf(x_grid, mu2, np.sqrt(var))
    p = normal_pdf(x_grid, 0.0, np.sqrt(4.0 + var))
    mask = q > 1e-300
    kl_noise.append(_trapz(q[mask] * (np.log(q[mask]) - np.log(p[mask])), x_grid[mask]))
kl_noise = np.array(kl_noise)
print("加噪后的 KL(真实分布 || 最佳单高斯)：")
for s, k in zip(sigmas, kl_noise):
    print(f"  sigma={s:>4.2f}: KL={k:.6f} nats")

# ---------- 4. 序列膨胀的代价 ----------
L_patch, T_steps = 1024, 1000
print(f"朴素加噪自回归：序列 {L_patch} -> {L_patch * T_steps}，"
      f"注意力成本放大 {T_steps ** 2} 倍；分离扩散只需 {L_patch} 个干净 patch")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

axes[0].hist(values, bins=180, range=(-6, 6), density=True,
             color="#b8c9e0", label="双纹理像素直方图")
xs = np.linspace(-6, 6, 2000)
axes[0].plot(xs, normal_pdf(xs, 0.0, single_sd), "r-", lw=2, label="MSE 隐含的单高斯")
axes[0].plot(xs, 0.5 * normal_pdf(xs, mu1, sd) + 0.5 * normal_pdf(xs, mu2, sd),
             "k--", lw=2, label="真实双峰条件分布")
axes[0].set_xlabel("像素值", fontproperties=font)
axes[0].set_ylabel("密度", fontproperties=font)
axes[0].set_title("平方误差只能拟合条件均值", fontproperties=font)
axes[0].legend(prop=font, fontsize=9)
axes[0].grid(alpha=0.25)

names = ["行优先", "列优先", "螺旋"]
colors = ["#2c6fbb", "#d1495b", "#edae49"]
axes[1].bar(names, nll_trunc, color=colors)
axes[1].axhline(nll_exact[0] / d, color="k", ls="--", lw=1.5, label="精确联合熵/像素")
axes[1].set_ylabel("每像素 NLL（nats）", fontproperties=font)
axes[1].set_title("截断上下文下排序改变似然", fontproperties=font)
axes[1].legend(prop=font, fontsize=9)
axes[1].grid(alpha=0.25, axis="y")

axes[2].semilogy(sigmas, kl_noise, "o-", color="#2c6fbb", lw=2, label="KL(带噪真实 || 单高斯)")
axes[2].set_xlabel("加噪标准差 σ", fontproperties=font)
axes[2].set_ylabel("KL / nats", fontproperties=font)
axes[2].set_title("加噪让高斯假设逐渐成立", fontproperties=font)
axes[2].legend(prop=font, fontsize=9)
axes[2].grid(alpha=0.25, which="both")

plt.tight_layout()
out = "fig_07_21_multimodal_ar.png"
if os.path.exists(out):
    os.remove(out)
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"图表已保存至 {out}")
