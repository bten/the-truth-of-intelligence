# -*- coding: utf-8 -*-
"""5.3.16 切片 Wasserstein 距离的极小极大估计——投影数必须随样本增长

论文：Computationally Efficient Minimax Estimation of Sliced Wasserstein
      Distances (arXiv:26989, Douzal, Dieuleveut, Scornet, 2026-12-16)

核心结论：切片 Wasserstein 距离 SW_p 通过把测度投影到随机方向再取
  Wasserstein 距离来近似。作者建立：在 Sobolev 概率分布类上，估计
  SW 距离的极小极大速率要求投影数 L、控制变量数、重采样次数随样本
  量 n 增长（论文给出显式充分标度）；固定超参数的默认设置不保证收敛。
  方法用 Radon 变换的正则性传递 + 控制变量回归加速，在 Sobolev H^s
  (s 足够大) 时复杂度接近线性。

本脚本数值验证（二维演示，不证明论文一般定理）：
  1. 固定投影数 L：随 n 增大估计误差先降后停在"方向积分误差"地板；
  2. L 随 n 增长（按幂律 L ∝ n^alpha）：误差持续下降；
  3. 误差分解：抽样误差（n）与方向离散误差（L）的独立贡献；
  4. 控制变量回归加速：引入已知期望的控制变量降低方差。

运行：python ch10_sliced_wasserstein_minimax.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            pass
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(fname='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['axes.unicode_minus'] = False

rng = np.random.default_rng(20261216)


def sample_mixture(n, means, covs, weights):
    """二维高斯混合采样。"""
    k = len(means)
    idx = rng.choice(k, size=n, p=weights)
    out = np.empty((n, 2))
    for i in range(k):
        m = idx == i
        out[m] = rng.multivariate_normal(means[i], covs[i], size=m.sum())
    return out


def w1_1d_sorted(x, y):
    """一维 W1：排序后平均绝对差。"""
    x = np.sort(x)
    y = np.sort(y)
    n = min(len(x), len(y))
    return float(np.mean(np.abs(x[:n] - y[:n])))


def sw2_estimator(X, Y, L):
    """SW1 的随机方向估计：L 个均匀方向，每个方向取投影后的一维 W1。"""
    thetas = rng.uniform(0, np.pi, L)
    u = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)
    vals = [w1_1d_sorted(X @ u[l], Y @ u[l]) for l in range(L)]
    return float(np.mean(vals))


def sw1_reference(X, Y, L=20000, n_mc=8):
    """高精度参照：多批方向取平均。"""
    vals = [sw2_estimator(X, Y, L // n_mc) for _ in range(n_mc)]
    return float(np.mean(vals))


# 两个轻度不同的混合分布（Sobolev 正则：高斯混合光滑）
means_A = [(-0.5, -0.5), (0.8, 0.3)]
means_B = [(-0.45, -0.55), (0.85, 0.25)]
covA = [np.eye(2) * 0.25, np.eye(2) * 0.35]
covB = [np.eye(2) * 0.25, np.eye(2) * 0.35]
wAB = [0.5, 0.5]

# 参照值（大样本 + 大 L）
X_ref = sample_mixture(60000, means_A, covA, wAB)
Y_ref = sample_mixture(60000, means_B, covB, wAB)
sw_true = sw1_reference(X_ref, Y_ref, L=24000)
print(f"参照 SW1 ≈ {sw_true:.5f}")

# ---------- 1. 固定 L 的误差地板 ----------
print("\n=== 1. 固定投影数：误差存在方向离散地板 ===")
ns = [500, 1000, 2000, 4000, 8000]
L_fixed = 4
errs_fixed = []
for n in ns:
    e = []
    for rep in range(8):
        X = sample_mixture(n, means_A, covA, wAB)
        Y = sample_mixture(n, means_B, covB, wAB)
        est = sw2_estimator(X, Y, L_fixed)
        e.append(abs(est - sw_true))
    errs_fixed.append(np.mean(e))
errs_fixed = np.array(errs_fixed)
print(f"n: {ns}")
print(f"固定 L={L_fixed} 的误差: {np.round(errs_fixed, 5)}")
print(f"误差比 n=8000/n=500 = {errs_fixed[-1]/errs_fixed[0]:.3f}（未按 n^-1/2 下降）")

# ---------- 2. L 随 n 增长恢复下降 ----------
print("\n=== 2. 投影数随 n 增长（L ∝ n^0.5）：误差恢复下降 ===")
errs_grow = []
for n in ns:
    L = max(8, int(16 * np.sqrt(n / 500)))
    e = []
    for rep in range(6):
        X = sample_mixture(n, means_A, covA, wAB)
        Y = sample_mixture(n, means_B, covB, wAB)
        e.append(abs(sw2_estimator(X, Y, L) - sw_true))
    errs_grow.append(np.mean(e))
errs_grow = np.array(errs_grow)
print(f"L 随 n: {[max(8, int(32*np.sqrt(n/500))) for n in ns]}")
print(f"误差: {np.round(errs_grow, 5)}")
sl_grow = np.polyfit(np.log(ns), np.log(errs_grow), 1)[0]
sl_fixed = np.polyfit(np.log(ns), np.log(errs_fixed), 1)[0]
print(f"log-log 斜率：固定 L = {sl_fixed:.3f}；L~sqrt(n) = {sl_grow:.3f}（理论 -1/2 = -0.5）")
assert sl_fixed > sl_grow + 0.1, "增长 L 的斜率应更陡"
assert -0.9 < sl_grow < -0.2, "L 随 n 增长时斜率应接近 -1/2（演示性）"

# ---------- 3. 误差分解：抽样 vs 方向离散 ----------
print("\n=== 3. 误差分解 ===")
# 大样本（n=40000）下只变 L：纯方向离散误差
X_big = sample_mixture(40000, means_A, covA, wAB)
Y_big = sample_mixture(40000, means_B, covB, wAB)
Ls = [4, 8, 16, 32, 64, 128, 256]
errs_L = [abs(sw2_estimator(X_big, Y_big, L) - sw_true) for L in Ls]
sl_L = np.polyfit(np.log(Ls), np.log(errs_L), 1)[0]
print(f"大样本下对 L 的 log-log 斜率 = {sl_L:.3f}（方向离散误差 ~ L^{-1/2}）")
print("errs_L =", np.round(errs_L, 5))
assert errs_L[-1] <= errs_L[0], "方向离散误差末点不应高于首点"

# ---------- 4. 控制变量方差缩减 ----------
print("\n=== 4. 控制变量回归：降低方向抽样方差 ===")
# 已知期望的控制变量 g(theta)：如 E[|<u, m1>|] 的解析值难求；
# 用易算的控制变量：方向二阶矩 E[<u,v>^2]=1/2。取控制变量
# h(theta) = 一维 W2^2 的解析近似（对高斯投影 W2^2 = |mu_A-mu_B|^2 ...）
# 演示用：以"L=1 的原始估计"对"解析可计算的线性泛函"回归校正。
# 简化实现：取控制变量 c_l = <u_l, dmu>^2 的均值（期望 = |dmu|^2/2 已知），
# 修正估计 = mean(vals) + beta*(known_mean - mean(c_l))，beta 由回归估计。
dmu = np.array(means_B[0]) - np.array(means_A[0])
dmu2 = float(dmu @ dmu)
def sw_cv_estimator(X, Y, L, n_cv=64):
    """控制变量版：同时算 c_l 与 v_l，用协方差回归校正。"""
    thetas = rng.uniform(0, np.pi, L)
    u = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)
    vals = np.array([w1_1d_sorted(X @ u[l], Y @ u[l]) for l in range(L)])
    cvals = np.array([float((u[l] @ dmu) ** 2) for l in range(L)])
    # 已知 E[c] = |dmu|^2 * E[cos^2] = dmu2 * 1/2
    c_known = dmu2 / 2
    # 用独立批估计 beta = Cov(v,c)/Var(c)
    thetas2 = rng.uniform(0, np.pi, n_cv)
    u2 = np.stack([np.cos(thetas2), np.sin(thetas2)], axis=1)
    v2 = np.array([w1_1d_sorted(X @ u2[l], Y @ u2[l]) for l in range(n_cv)])
    c2 = np.array([float((u2[l] @ dmu) ** 2) for l in range(n_cv)])
    beta = np.cov(v2, c2)[0, 1] / max(np.var(c2), 1e-12)
    return float(vals.mean() + beta * (c_known - cvals.mean())), beta

n_mid = 2000
raw_errs, cv_errs = [], []
for rep in range(30):
    X = sample_mixture(n_mid, means_A, covA, wAB)
    Y = sample_mixture(n_mid, means_B, covB, wAB)
    raw = sw2_estimator(X, Y, 16)
    cv, _ = sw_cv_estimator(X, Y, 16)
    raw_errs.append(abs(raw - sw_true))
    cv_errs.append(abs(cv - sw_true))
raw_errs = np.array(raw_errs)
cv_errs = np.array(cv_errs)
print(f"L=16, n={n_mid}：原始估计平均误差 = {raw_errs.mean():.5f}")
print(f"控制变量校正后平均误差 = {cv_errs.mean():.5f}（方差缩减 "
      f"{1 - cv_errs.var()/raw_errs.var():.1%}）")
assert cv_errs.var() < raw_errs.var(), "控制变量应降低方差"

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

axes[0].loglog(ns, errs_fixed, 'o-', color='#c0392b',
               label=f'固定 $L={L_fixed}$（斜率 {sl_fixed:.2f}）')
axes[0].loglog(ns, errs_grow, 's-', color='#27ae60',
               label=f'$L\\propto\\sqrt{{n}}$（斜率 {sl_grow:.2f}）')
axes[0].loglog(ns, errs_fixed[0] * (np.array(ns) / ns[0]) ** -0.5, 'k:',
               alpha=0.6, label='$n^{-1/2}$ 参照')
axes[0].set_xlabel('样本量 $n$')
axes[0].set_ylabel('|估计 - 参照|')
axes[0].set_title('固定投影数存在误差地板\n$L$ 必须随 $n$ 增长（极小极大标度）',
                  fontproperties=cn, fontsize=11)
axes[0].legend(fontsize=8)

axes[1].loglog(Ls, errs_L, 'o-', color='#2980b9',
               label=f'斜率 {sl_L:.2f}（理论 -1/2）')
axes[1].loglog(Ls, errs_L[0] * (np.array(Ls) / Ls[0]) ** -0.5, 'k:',
               alpha=0.6, label='$L^{-1/2}$')
axes[1].set_xlabel('投影数 $L$（$n=40000$）')
axes[1].set_ylabel('方向离散误差')
axes[1].set_title('误差分解：方向离散项', fontproperties=cn, fontsize=11)
axes[1].legend(fontsize=8)

axes[2].hist(raw_errs, bins=15, alpha=0.6, color='#c0392b', label='原始 L=16')
axes[2].hist(cv_errs, bins=15, alpha=0.6, color='#27ae60', label='控制变量校正')
axes[2].set_xlabel('|估计 - 参照|（30 次重复）')
axes[2].set_ylabel('频数')
axes[2].set_title('控制变量回归降低方差', fontproperties=cn, fontsize=11)
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_10_sliced_wasserstein_minimax.png'), dpi=120)
print("\n[OK] 配图已保存，全部断言通过")
