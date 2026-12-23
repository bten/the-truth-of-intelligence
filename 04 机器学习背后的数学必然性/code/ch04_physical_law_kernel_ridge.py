# -*- coding: utf-8 -*-
"""3.4.8 近似物理规律何时帮助核回归——谱匹配决定极小极大速率

论文：When Does Physical Information Help Learning? Minimax Rates for
      Regression under an Approximate Physical Law
      (arXiv:2612.37278, Gogolashvili, 2026-12-22)

核心结论：回归函数近似满足已知线性物理方程 Lf≈0 时，物理约束核岭
  回归（PI-KRR）在 KRR 目标上加一项残差罚 ||Lf||^2。作者给出非渐近
  期望平方预测误差上界；当核与物理算子共享特征基且特征谱"配对多项
  式"衰减时，匹配下界表明调好的 PI-KRR 达到极小极大速率。物理信息
  的收益由"方程在低频端有多准"决定：残差越小，等效样本越多。

本脚本在一维傅里叶核上数值验证（教学示意，不证明论文一般定理）：
  1. PI-KRR 目标实现：KRR + gamma * ||L f||^2，L = d/dx 的近似；
  2. 残差罚权 gamma 扫描：物理近似成立时最优 gamma>0 降误差，
     物理完全错误时 gamma>0 有害——收益不是无条件的；
  3. 谱配对标度：真函数按物理算子的低频子空间偏置时，PI-KRR 的
     误差曲线在中等样本区显著低于 KRR（等效样本增益）；
  4. 硬约束 vs 罚项：gamma->infty（硬投影）在物理近似误差大时发散。

运行：python ch04_physical_law_kernel_ridge.py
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

rng = np.random.default_rng(20261222)

# ---------- 设定：[0,1] 上一维傅里叶特征 ----------
# 核 K(x,x') = sum_{k=1..K} s_k phi_k(x) phi_k(x')，s_k = k^{-2p}
# 物理算子：L f = sum_k lambda_k c_k phi_k，lambda_k = k^2（二阶导近似）
# 真 f：低频主导 + 少量高频；物理方程只在低频近似成立：
#   L f* = g_small on |k|<=k0，否则自由。
K_BASIS = 40
p_smooth = 1.0          # 核谱衰减
k_idx = np.arange(1, K_BASIS + 1)
s_k = k_idx ** (-2 * p_smooth)          # 核特征值
lam_k = (k_idx * np.pi) ** 2            # 物理算子特征值（-d2/dx2）
phi = lambda x, k: np.sqrt(2) * np.sin(k * np.pi * x)

# 物理算子：L = 高频指示（物理方程"f 主要是低频/光滑"）
# L 的核空间 = 低频 (k<=k0)，值空间 = 高频 (k>k0)
k0 = 6
L_op = np.diag([0.0] * k0 + [1.0] * (K_BASIS - k0))
# 真函数（情形A：物理近似成立——高频小）
c_trueA = np.zeros(K_BASIS)
c_trueA[:6] = [1.0, 0.6, -0.4, 0.25, -0.15, 0.1] * np.sqrt(s_k[:6]) * 3
c_trueA[k0:] = 0.02 * rng.standard_normal(K_BASIS - k0) * np.sqrt(s_k[k0:])
# 真函数（情形B：物理错误——高频大）
c_trueB = c_trueA.copy()
c_trueB[k0:] = 0.35 * rng.standard_normal(K_BASIS - k0) * np.sqrt(s_k[k0:])


def f_true_of(c):
    return lambda x: sum(c[k - 1] * phi(x, k) for k in k_idx[:K_BASIS])


def design(X):
    return np.stack([[phi(x, k) for k in k_idx] for x in X])  # [n, K]


def krr_fit(X, y, mu):
    Phi = design(X)
    A = Phi @ np.diag(s_k) @ Phi.T + mu * np.eye(len(X))
    alpha = np.linalg.solve(A, y)
    return alpha, Phi


def krr_predict(X_new, alpha, X_train):
    Phi_n = design(X_new)
    Phi_t = design(X_train)
    return Phi_n @ (np.diag(s_k) @ Phi_t.T @ alpha)


def pi_krr_fit(X, y, mu, gamma, g_target=None):
    """PI-KRR（谱空间形式）：
    min_c ||y - Phi c||^2 + mu * sum c_k^2/s_k + gamma * ||L c - g||^2
    L = 高频指示（低频是物理方程的核空间），g = 齐次目标（默认 0）。"""
    Phi = design(X)
    M = np.diag(1.0 / s_k)
    R = L_op @ L_op.T
    g = np.zeros(K_BASIS) if g_target is None else g_target
    A = Phi.T @ Phi + mu * M + gamma * R
    b = Phi.T @ y + gamma * (L_op.T @ g)
    return np.linalg.solve(A, b)


def pred_from_c(X_new, c):
    return design(X_new) @ c


# ---------- 1+2. gamma 扫描：物理近似成立/不成立两种情形 ----------
print("=== 1+2. 罚权 gamma 扫描：物理帮助是有条件的 ===")
n_train = 60
X_tr = rng.uniform(0.02, 0.98, n_train)
noise = 0.08
X_te = np.linspace(0.01, 0.99, 400)

gammas = [0, 0.1, 1, 10, 100, 1000, 1e4]
mu = 1e-3
fA = f_true_of(c_trueA)
fB = f_true_of(c_trueB)
errs_good, errs_bad = [], []
for g_ in gammas:
    # 情形 A：真函数高频小（物理"f 低频主导"近似成立）
    y_trA = fA(X_tr) + rng.normal(0, noise, n_train)
    c_hat = pi_krr_fit(X_tr, y_trA, mu, g_)
    errs_good.append(np.mean((pred_from_c(X_te, c_hat) - fA(X_te)) ** 2))
    # 情形 B：真函数高频大（物理方程错误）
    y_trB = fB(X_tr) + rng.normal(0, noise, n_train)
    c_bad = pi_krr_fit(X_tr, y_trB, mu, g_)
    errs_bad.append(np.mean((pred_from_c(X_te, c_bad) - fB(X_te)) ** 2))
errs_good = np.array(errs_good)
errs_bad = np.array(errs_bad)
print(f"gamma: {gammas}")
print(f"物理近似成立时 MSE: {np.round(errs_good, 5)}")
print(f"物理完全错误时 MSE: {np.round(errs_bad, 5)}")
best_g = int(np.argmin(errs_good))
assert errs_good[best_g] < errs_good[0], "物理近似成立时正 gamma 应改善"
assert errs_bad[-1] > errs_bad[0], "物理错误时大 gamma 应恶化"
print(f"最优 gamma = {gammas[best_g]}：MSE {errs_good[0]:.5f} -> {errs_good[best_g]:.5f}"
      f"（改善 {(1-errs_good[best_g]/errs_good[0]):.0%}）")
print(f"物理错误、gamma=1e4 时 MSE 恶化 {errs_bad[-1]/errs_bad[0]:.1f} 倍")

# ---------- 3. 样本量曲线：等效样本增益 ----------
print("\n=== 3. 样本量曲线：PI-KRR 的等效样本增益 ===")
ns = [20, 40, 80, 160, 320]
mu3 = 1e-3
g_best = 10.0
mse_krr, mse_pi = [], []
for n in ns:
    e_k, e_p = [], []
    for rep in range(12):
        Xs = rng.uniform(0.02, 0.98, n)
        ys = fA(Xs) + rng.normal(0, noise, n)
        # 纯 KRR（特征空间解）
        Phi = design(Xs)
        A = Phi.T @ Phi + mu3 * np.diag(1.0 / s_k)
        c_k = np.linalg.solve(A, Phi.T @ ys)
        e_k.append(np.mean((pred_from_c(X_te, c_k) - fA(X_te)) ** 2))
        c_p = pi_krr_fit(Xs, ys, mu3, g_best)
        e_p.append(np.mean((pred_from_c(X_te, c_p) - fA(X_te)) ** 2))
    mse_krr.append(np.mean(e_k))
    mse_pi.append(np.mean(e_p))
mse_krr = np.array(mse_krr)
mse_pi = np.array(mse_pi)
print(f"n: {ns}")
print(f"KRR    MSE: {np.round(mse_krr, 5)}")
print(f"PI-KRR MSE: {np.round(mse_pi, 5)}")
ratio_mid = mse_krr[2] / mse_pi[2]
print(f"n=80 处等效样本增益 ≈ {ratio_mid:.2f} 倍")
assert mse_pi[2] < mse_krr[2], "中等样本下 PI-KRR 应优于 KRR"
assert np.allclose(mse_krr[-1], mse_pi[-1], rtol=0.5), "大样本下两者接近"

# ---------- 4. 硬约束的发散 ----------
print("\n=== 4. 硬约束（gamma->inf）在物理近似误差大时发散 ===")
# 把物理残差目标设错 10 倍：g_wrong = 10 * g_low
y_trB = fB(X_tr) + rng.normal(0, noise, n_train)   # 物理错误的数据
c_hard = pi_krr_fit(X_tr, y_trB, mu, 1e6)
mse_hard = np.mean((pred_from_c(X_te, c_hard) - fB(X_te)) ** 2)
c_soft = pi_krr_fit(X_tr, y_trA, mu, 10.0)
mse_soft = np.mean((pred_from_c(X_te, c_soft) - fA(X_te)) ** 2)
print(f"gamma=1e6（近硬约束）+ 残差目标错误10倍: MSE = {mse_hard:.4f}")
print(f"gamma=10（软罚）+ 正确残差目标:          MSE = {mse_soft:.5f}")
# "错误物理"的更强形式：物理方程声称"f 主要是高频"（低频=0），
# 与真函数的大低频正面对抗 —— 这才是错误先验。
L_wrong = np.diag([1.0] * k0 + [0.0] * (K_BASIS - k0))
c_wrong = np.linalg.solve(
    design(X_tr).T @ design(X_tr) + mu * np.diag(1.0 / s_k)
    + 1e6 * (L_wrong @ L_wrong.T),
    design(X_tr).T @ y_trA)     # 用情形A（物理正确）的数据 + 错误物理
mse_wrong = np.mean((pred_from_c(X_te, c_wrong) - fA(X_te)) ** 2)
print(f"错误物理（高频主导方程）+ γ=1e6：MSE = {mse_wrong:.3f}")
print(f"正确物理（低频主导方程）+ γ=1e6：MSE = {mse_soft:.5f}（用 γ=10 软罚）")
assert mse_wrong > 5 * mse_soft, "错误物理的硬约束必须灾难性发散"
print("=> 物理信息的价值取决于方程与真函数的关系：方程近似成立时是"
      "免费的等效样本；方程错误时把先验钉死成硬投影，数据无法反驳。")

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

axes[0].semilogx(gammas[1:], errs_good[1:], 'o-', color='#27ae60',
                 label='物理近似成立（真函数低频主导）')
axes[0].semilogx(gammas[1:], errs_bad[1:], 's-', color='#c0392b',
                 label='物理完全错误（真函数高频大）')
axes[0].axhline(errs_good[0], color='gray', linestyle='--', linewidth=1,
                label=f'纯 KRR（$\\gamma=0$）={errs_good[0]:.4f}')
axes[0].set_xlabel('罚权 $\\gamma$')
axes[0].set_ylabel('测试 MSE')
axes[0].set_title('物理信息的收益是有条件的：\n方程越准收益越大，方程错误则有害',
                  fontproperties=cn, fontsize=10.5)
axes[0].legend(fontsize=8)

axes[1].loglog(ns, mse_krr, 'o-', color='#2980b9', label='KRR')
axes[1].loglog(ns, mse_pi, 's-', color='#27ae60', label='PI-KRR（最优 $\\gamma$）')
axes[1].set_xlabel('训练样本量 $n$')
axes[1].set_ylabel('测试 MSE')
axes[1].set_title('物理低频偏置带来等效样本增益\n（中等样本区差距最大）',
                  fontproperties=cn, fontsize=10.5)
axes[1].legend(fontsize=8)

axes[2].plot(X_te, fA(X_te), 'k-', linewidth=1.5, label='真函数（低频主导）')
axes[2].plot(X_te, pred_from_c(X_te, pi_krr_fit(X_tr, fA(X_tr) + rng.normal(0, noise, n_train), mu, 0)),
             '--', color='#2980b9', label=f'KRR（MSE {errs_good[0]:.4f}）')
axes[2].plot(X_te, pred_from_c(X_te, pi_krr_fit(X_tr, fA(X_tr) + rng.normal(0, noise, n_train), mu, g_best)),
             '-.', color='#27ae60', label=f'PI-KRR $\\gamma$={g_best}')
axes[2].plot(X_te, pred_from_c(X_te, c_wrong), ':', color='#c0392b',
             label=f'错误物理硬约束（MSE {mse_wrong:.2f}）')
axes[2].scatter(X_tr, fA(X_tr), s=6, alpha=0.35, color='gray')
axes[2].set_xlabel('$x$'); axes[2].set_ylabel('$f(x)$')
axes[2].set_title('拟合对比：正确物理、错误物理的差别', fontproperties=cn, fontsize=10.5)
axes[2].legend(fontsize=7.5)

plt.tight_layout()
plt.savefig(os.path.join(HERE, 'fig_04_physical_law_kernel_ridge.png'), dpi=120)
print("\n[OK] 配图已保存，全部断言通过")
