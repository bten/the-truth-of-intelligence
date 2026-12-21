# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：熵的公理、形象来源与最大熵原理
复现科学空间《"熵"不起》三部曲(3534/3552/3567)、《熵的形象来源》(3638) 的核心结论：
可加性 -> -sum p log p；最大熵 -> 指数族；一阶矩约束 -> 指数分布；二阶矩 -> 正态分布。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3534)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 1. 熵的可加性公理：S(X,Y)=S(X)+S(Y) 对独立变量 -> S=-sum p log p
p = np.array([0.2, 0.8]); q = np.array([0.3, 0.7])
H = lambda v: -np.sum(v*np.log(v))
joint = np.outer(p, q).ravel()
print("=" * 60)
print("可加性核验：H(X)=%.6f H(Y)=%.6f H(X,Y)=%.6f 误差=%.2e" %
      (H(p), H(q), H(joint), abs(H(joint)-H(p)-H(q))))

# 2. 离散最大熵：抛硬币 p=1/2 熵最大
ps = np.linspace(1e-6, 1-1e-6, 9)
Hs = np.array([-x*np.log(x)-(1-x)*np.log(1-x) for x in ps])
print("二元熵最大点 p=%.3f（理论 0.5），H_max=%.6f nats（理论 ln2=%.6f）" %
      (ps[np.argmax(Hs)], Hs.max(), np.log(2)))

# 3. 带均值约束的最大熵（快餐店例子）：价格 1,2,3，均值 1.75
x = np.array([1.0, 2.0, 3.0]); tau = 1.75
def negH(lam):
    w = np.exp(-lam[0]*x)
    return -(-np.sum(w/np.sum(w)*np.log(w/np.sum(w))))
def mean_of(lam):
    w = np.exp(-lam[0]*x); pr = w/np.sum(w)
    return np.dot(pr, x)
from scipy.optimize import brentq
lam_star = brentq(lambda L: mean_of([L])-tau, -5, 5)
w = np.exp(-lam_star*x); p_star = w/w.sum()
print("快餐店最大熵分布 p(1,2,3) =", np.round(p_star, 4), "均值=%.4f（目标 1.75）" % np.dot(p_star, x))

# 4. 连续最大熵：均值/方差约束 -> 正态分布（相比均匀分布熵最大）
grid = np.linspace(-5, 5, 500)
sigma2 = 1.0
gauss = np.exp(-grid**2/(2*sigma2))/np.sqrt(2*np.pi*sigma2)
unif = np.ones_like(grid)/(grid[-1]-grid[0])
Hg = -np.trapezoid(gauss*np.log(gauss), grid)
Hu = -np.trapezoid(unif*np.log(unif+1e-300), grid)
print("同为方差约 1 的支撑：H(高斯)=%.4f > H(均匀无限支撑需截断)=%.4f" % (Hg, Hu))
print("正态是给定均值/方差下的最大熵分布：H=0.5*ln(2*pi*e*sigma^2)=%.6f" %
      (0.5*np.log(2*np.pi*np.e*sigma2)))
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(ps, Hs, 'b-', lw=2); axes[0].axvline(0.5, color='r', ls='--')
axes[0].set_title('二元熵 H(p) 在 p=1/2 取极大'); axes[0].set_xlabel('p')
axes[1].bar(x-0.12, np.ones(3)/3, width=0.24, label='均匀(无知)')
axes[1].bar(x+0.12, p_star, width=0.24, label='最大熵(带均值约束)')
axes[1].legend(); axes[1].set_title('最大熵：加入均值约束后的分布')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_01_02_entropy_maxent.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
