"""
贝叶斯优化——GP 后验与采集函数的必然性

依据仓库：bayesian-optimization/BayesianOptimization
核心：
  黑盒优化的目标函数评估昂贵，不能像梯度下降那样大量查询。
  贝叶斯优化用高斯过程建模目标函数后验 f ~ GP(μ, k)，
  再用采集函数（acquisition function）决定下一个评估点：
    - UCB（置信上界）: a(x) = μ(x) + κ·σ(x)  ——乐观面对不确定性（OFU）
    - EI（期望改进）:  a(x) = E[(f(x) - f_best)^+] ——解析可算的期望改进
  探索-利用权衡被编码进采集函数：μ 高（利用已知好点）+ σ 大（探索未知）。

本脚本用纯 NumPy 验证：
  1) GP 后验均值/方差随观测更新（不确定性在观测点坍缩）；
  2) EI 的解析公式 vs 蒙特卡洛数值积分一致；
  3) 贝叶斯优化循环在合成黑盒函数上逐步逼近最优（对比随机搜索）。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

rng = np.random.default_rng(13)

def rbf_kernel(X1, X2, l=0.2):
    d2 = np.sum(X1**2,axis=1)[:,None] + np.sum(X2**2,axis=1)[None,:] - 2*X1@X2.T
    return np.exp(-d2/(2*l**2))

def gp_posterior(X_obs, y_obs, X_query, noise=1e-6, l=0.2):
    K = rbf_kernel(X_obs, X_obs, l) + noise*np.eye(len(X_obs))
    Ks = rbf_kernel(X_query, X_obs, l)
    Kss = rbf_kernel(X_query, X_query, l)
    Kinv_y = np.linalg.solve(K, y_obs)
    mu = Ks @ Kinv_y
    var = np.diag(Kss) - np.sum((Ks @ np.linalg.inv(K)) * Ks, axis=1)
    return mu, np.sqrt(np.maximum(var, 0))

# ============ 1) GP 后验不确定性坍缩 ============
X_obs = np.array([[0.2],[0.5],[0.8]])
y_obs = np.sin(2*np.pi*X_obs[:,0])
X_grid = np.linspace(0,1,200)[:,None]
mu, sigma = gp_posterior(X_obs, y_obs, X_grid)
obs_std = [sigma[np.argmin(np.abs(X_grid[:,0]-x[0]))] for x in X_obs]
print("观测点处 GP 后验标准差（应趋近 0）：", [f"{s:.2e}" for s in obs_std])

# ============ 2) EI 解析公式 vs 蒙特卡洛 ============
# EI(x) = (mu - f_best - ξ)Φ(z) + σφ(z),  z=(mu-f_best-ξ)/σ
from math import erf
_erf_vec = np.vectorize(erf)
Phi = lambda z: 0.5*(1+_erf_vec(np.asarray(z)/np.sqrt(2)))
phi = lambda z: np.exp(-0.5*np.asarray(z)**2)/np.sqrt(2*np.pi)

def EI_analytic(mu, sigma, f_best, xi=0.01):
    z = (mu - f_best - xi) / np.maximum(sigma, 1e-12)
    return (mu - f_best - xi)*Phi(z) + sigma*phi(z)

f_best = y_obs.max()
# 在某个候选点验证
xc = np.array([[0.35]])
mu_c, sig_c = gp_posterior(X_obs, y_obs, xc)
ei_exact = EI_analytic(mu_c[0], sig_c[0], f_best)
# 蒙特卡洛：从后验 N(mu_c, sig_c^2) 采样，估计 E[(f-f_best)^+]
samples = mu_c[0] + sig_c[0]*rng.normal(size=200000)
ei_mc = np.maximum(samples - f_best, 0).mean()
print(f"EI 解析值 = {ei_exact:.6f}, 蒙特卡洛 = {ei_mc:.6f}, 差 = {abs(ei_exact-ei_mc):.2e}")

# ============ 3) 贝叶斯优化循环 vs 随机搜索 ============
def blackbox(x):
    """黑盒目标：多峰函数，全局最优在 x≈0.68。"""
    return np.sin(6*x[0]-0.5) + 0.5*np.cos(12*x[0]) - 0.1*x[0]**2

x_true = np.linspace(0,1,1000)[:,None]
f_true = np.sin(6*x_true[:,0]-0.5) + 0.5*np.cos(12*x_true[:,0]) - 0.1*x_true[:,0]**2
x_opt = x_true[f_true.argmax()][0]; f_opt = f_true.max()

def bo_run(n_init=3, n_iter=7, l=0.2):
    Xo = rng.uniform(0,1,(n_init,1)); yo = np.array([blackbox(x) for x in Xo])
    best_hist = [yo.max()]
    for _ in range(n_iter):
        mu, sig = gp_posterior(Xo, yo, X_grid, l=l)
        ei = EI_analytic(mu, sig, yo.max())
        x_next = X_grid[ei.argmax()]
        Xo = np.vstack([Xo, x_next]); yo = np.append(yo, blackbox(x_next))
        best_hist.append(yo.max())
    return Xo, yo, best_hist

def random_run(n_total=10):
    Xo = rng.uniform(0,1,(n_total,1)); yo = np.array([blackbox(x) for x in Xo])
    return np.maximum.accumulate(yo).tolist()

# 多次运行取平均，平滑随机性
n_trials = 25
bo_curves, rand_curves = [], []
for _ in range(n_trials):
    _, _, bo = bo_run(); bo_curves.append(bo)
    rand_curves.append(random_run())
Lcurve = min(min(len(c) for c in bo_curves), min(len(c) for c in rand_curves))
bo_best = np.mean([c[:Lcurve] for c in bo_curves], axis=0)
rand_best = np.mean([c[:Lcurve] for c in rand_curves], axis=0)
print(f"\n全局最优 f* ≈ {f_opt:.4f} @ x={x_opt:.3f}")
print(f"BO  {Lcurve} 次评估平均最优 = {bo_best[-1]:.4f}（{n_trials} 次运行平均）")
print(f"随机 {Lcurve} 次评估平均最优 = {rand_best[-1]:.4f}")
print(f"BO 相对随机的平均优势 = {bo_best[-1]-rand_best[-1]:+.4f}")

# ============ 绘图 ============
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

# 图1：GP 后验与不确定性坍缩
axes[0].plot(X_grid[:,0], mu, 'b-', lw=2, label='GP 后验均值')
axes[0].fill_between(X_grid[:,0], mu-2*sigma, mu+2*sigma, alpha=0.2, color='b', label='±2σ')
axes[0].plot(X_obs[:,0], y_obs, 'ro', ms=7, label='观测点')
axes[0].plot(X_grid[:,0], np.sin(2*np.pi*X_grid[:,0]), 'g--', lw=1, alpha=0.6, label='真函数')
axes[0].set_title('GP 后验：观测点不确定性坍缩'); axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)

# 图2：EI 采集函数
mu_full, sig_full = gp_posterior(X_obs, y_obs, X_grid)
ei_full = EI_analytic(mu_full, sig_full, f_best)
axes[1].plot(X_grid[:,0], ei_full, 'r-', lw=2)
axes[1].axvline(X_grid[ei_full.argmax()][0], color='k', ls='--', label=f'下一个评估点 x={X_grid[ei_full.argmax()][0]:.2f}')
axes[1].set_xlabel('$x$'); axes[1].set_ylabel('EI(x)')
axes[1].set_title('期望改进 EI：探索-利用的解析权衡'); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

# 图3：BO vs 随机搜索
axes[2].plot(range(1,len(bo_best)+1), bo_best, 'o-', color='tab:blue', lw=2, label='贝叶斯优化')
axes[2].plot(range(1,len(rand_best)+1), rand_best, 's--', color='tab:orange', lw=1.5, label='随机搜索')
axes[2].axhline(f_opt, color='k', ls=':', lw=1, label=f'全局最优 {f_opt:.3f}')
axes[2].set_xlabel('评估次数'); axes[2].set_ylabel('迄今最优值')
axes[2].set_title('BO 用更少评估逼近最优'); axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_03_04_bayesian_opt.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"\n配图已保存：{out}")
