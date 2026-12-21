# -*- coding: utf-8 -*-
"""
语言模型里“无法预测的词”：类别数远大于维度时，某些类别永远不可能是 argmax。

  类别 k 可预测  <=>  存在 z 使 <w_k,z>+b_k > <w_i,z>+b_i  (所有 i≠k)
  记 Δw_i = w_k - w_i，则上式等价于  min_i <Δw_i, z> > 0。
  因此 k 不可预测  <=>  对任意 z 都有 min_i <Δw_i,z> <= 0
                  <=>  0 落在 {Δw_i} 的锥包/凸包内部（Gordan 定理）。
  判据：min_{alpha in simplex} ||sum_i alpha_i Δw_i|| = 0。

  例（d=2, n=5）：w5=(1,1)，w1=(1,2)，w2=(2,1)，w3=(1,0)，w4=(0,1)，
  四条差向量恰是 ±e1, ±e2，任何单位 z 都与之夹角 >=90°，故 5 不可预测。
  若所有 ||w_i|| 相等（都在球面上），球面严格凸，每个点都是顶点，必可预测。

参考：苏剑林《你的语言模型有没有“无法预测的词”？》
      https://spaces.ac.cn/archives/9046

运行：python ch02_unpredictable_words.py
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
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(4)


def frank_wolfe(D, iters=400, tol=1e-12):
    """min_{alpha in simplex} ||D alpha||^2，D 的每一列是一条 Δw_i。"""
    n = D.shape[1]
    alpha = np.ones(n) / n
    hist = []
    for _ in range(iters):
        c = D @ alpha
        g = D.T @ c
        i = int(np.argmin(g))
        v = np.zeros(n)
        v[i] = 1.0
        step = v - alpha
        dv = D @ step
        denom = dv @ dv
        if denom < 1e-30:
            break
        gamma = float(np.clip(-(c @ dv) / denom, 0.0, 1.0))
        alpha = alpha + gamma * step
        hist.append(np.linalg.norm(D @ alpha))
        if gamma < tol:
            break
    return float(np.linalg.norm(D @ alpha)), hist


# ---------- 1. 构造 d=2 的反例 ----------
W = np.array([[1.0, 2.0],    # w1
              [2.0, 1.0],    # w2
              [1.0, 0.0],    # w3
              [0.0, 1.0],    # w4
              [1.0, 1.0]])   # w5，候选“不可预测”类
k = 4
D = (W[:k] - W[k]).T                     # 2 x 4

norm_fw, hist = frank_wolfe(D)
# 直接扫描 z 的方向：max_theta min_i <Δw_i, z>
thetas = np.linspace(0, 2 * np.pi, 2001)
z = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)
min_scores = (z @ D).min(axis=1)          # 每个 z 的最差对手
margin = min_scores.max()

print("=== 反例：d=2, n=5，类别 5 不可预测 ===")
print(f"四条差向量 = {D.T.tolist()}")
print(f"max_z min_i <Δw_i, z> = {margin:+.4f}  （<=0 即不可预测）")
print(f"Frank-Wolfe  min_alpha ||Σ α_i Δw_i|| = {norm_fw:.2e}  （0 表示 0 在凸包内）")

# ---------- 2. 等模长时必可预测 ----------
unit = rng.normal(size=(12, 2))
unit /= np.linalg.norm(unit, axis=1, keepdims=True)
mins = []
for kk in range(0, 12, 3):
    Dk = (np.delete(unit, kk, axis=0) - unit[kk]).T
    mins.append(frank_wolfe(Dk, iters=200)[0])
print(f"\n等模长（都在单位圆上）时 min 距离的范围 = "
      f"[{min(mins):.3f}, {max(mins):.3f}]，均 > 0，全部可预测")

# ---------- 3. 随机高斯下的经验比例 ----------
def frac_unargmaxable(dim, ncls, trials=150):
    bad = 0
    total = 0
    for _ in range(trials):
        Wt = rng.normal(size=(ncls, dim))
        for kk in range(ncls):
            Dk = (np.delete(Wt, kk, axis=0) - Wt[kk]).T
            v = frank_wolfe(Dk, iters=120)[0]
            bad += (v < 1e-6)
            total += 1
    return bad / total


f_d2 = frac_unargmaxable(2, 5, trials=80)
f_d8 = frac_unargmaxable(8, 40, trials=8)
print(f"\n随机高斯：d=2,n=5 的不可预测比例 = {f_d2:.3f}；"
      f"d=8,n=40 的比例 = {f_d8:.4f}")

# ---------- 4. 语言模型尺度 ----------
d_lm, n_lm = 768, 3000
Wl = rng.normal(size=(n_lm, d_lm))
Wl /= np.linalg.norm(Wl, axis=1, keepdims=True)     # 等模长
lm_mins = []
for kk in [0, 1500]:
    Dk = (np.delete(Wl, kk, axis=0) - Wl[kk]).T
    lm_mins.append(frank_wolfe(Dk, iters=60)[0])

# 让模长差异极大：wi = r_i * u_i，r_i 取对数正态
Wn = Wl * np.exp(rng.normal(scale=0.8, size=(n_lm, 1)))
norms = np.linalg.norm(Wn, axis=1)
k_small = int(np.argmin(norms))
Dk = (np.delete(Wn, k_small, axis=0) - Wn[k_small]).T
small_norm_dist = frank_wolfe(Dk, iters=120)[0]

print(f"\n语言模型尺度 d={d_lm}, n={n_lm}（n/d = {n_lm / d_lm:.1f}）：")
print(f"  等模长时 min 距离 = {['%.3f' % v for v in lm_mins]}，远离 0（无不可预测词）")
print(f"  模长差异大时，最小模长类别 ||w|| = {norms[k_small]:.3f}"
      f"（中位数 {np.median(norms):.3f}），min 距离降到 {small_norm_dist:.4f}")

# ---------- 作图 ----------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

ax = axes[0]
ax.scatter(W[:k, 0], W[:k, 1], c="tab:blue", s=70, zorder=3,
           label="类别 1–4")
ax.scatter(W[k, 0], W[k, 1], c="tab:red", s=90, marker="*", zorder=3,
           label="类别 5（不可预测）")
for i in range(k):
    ax.annotate("", xy=W[i], xytext=W[k],
                arrowprops=dict(arrowstyle="->", color="gray", lw=1.2))
    ax.text(*(W[i] + W[k]) / 2 + 0.03, f"$\\Delta w_{i+1}$", fontsize=9)
ax.set_xlabel("$w^{(1)}$")
ax.set_ylabel("$w^{(2)}$")
ax.set_title("(a) 四条差向量恰为 $\\pm e_1,\\pm e_2$")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
ax.set_xlim(-0.3, 2.6)
ax.set_ylim(-0.3, 2.6)

ax = axes[1]
ax.plot(thetas, min_scores, lw=1.8, label=r"$\min_i\langle\Delta w_i,z(\theta)\rangle$")
ax.axhline(0, color="k", ls="--", lw=1)
ax.axhline(margin, color="tab:red", ls=":", lw=1.2,
           label=f"上确界 {margin:+.3f} < 0")
ax.set_xlabel(r"$z$ 的角度 $\theta$")
ax.set_ylabel("最差对手的分数差")
ax.set_title("(b) 任意方向都输给某个对手")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

ax = axes[2]
ax.plot(hist, lw=2, label="构造的反例")
D_eq = (np.delete(unit, 0, axis=0) - unit[0]).T
_, hist_eq = frank_wolfe(D_eq, iters=400)
ax.plot(hist_eq, lw=2, ls="--", label="等模长随机（可预测）")
ax.set_xlabel("Frank-Wolfe 迭代")
ax.set_ylabel(r"$\|\sum_i\alpha_i\Delta w_i\|$")
ax.set_title("(c) 凸包判据：是否收敛到 0")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
ax.set_yscale("log")
ax.set_yticks([1e-12, 1e-8, 1e-4, 1e0])
ax.set_yticklabels(["1e-12", "1e-8", "1e-4", "1e0"])

plt.tight_layout()
plt.savefig("fig_07_02_unpredictable_words.png", dpi=150, bbox_inches="tight")
print("\n图已保存：fig_07_02_unpredictable_words.png")
