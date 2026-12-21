# -*- coding: utf-8 -*-
"""
第3章 前沿进展配套代码：积分估计的极值原理——Jensen 不等式的变分下界
复现科学空间《积分估计的极值原理》(3630)：
I(eps)=int exp(-x^2-eps x^4)dx 用高斯权重 + Jensen 给出下界，再对参数 p 取极大。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3630)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def I_exact(eps):
    return quad(lambda x: np.exp(-x*x-eps*x**4), -np.inf, np.inf, limit=200)[0]


def lower_bound(eps, p):
    # sqrt(pi/p) * exp((p-1)/(2p) - 3eps/(4p^2))，见文中推导
    return np.sqrt(np.pi/p)*np.exp((p-1)/(2*p) - 3*eps/(4*p**2))


def best_lower(eps):
    r = minimize_scalar(lambda p: -lower_bound(eps, p), bounds=(0.05, 20), method='bounded')
    return lower_bound(eps, r.x), r.x

print("=" * 60)
print("积分估计的变分下界（Jensen + 对 p 取极大）：")
print("  eps      I(精确)     下界(最优p)      最优p     相对误差")
for eps in [0, 1, 10, 100]:
    Ie = I_exact(eps)
    lb, p = best_lower(eps)
    print("  %5.0f   %10.6f   %10.6f   %8.4f   %7.3f%%" % (eps, Ie, lb, p, 100*(Ie-lb)/Ie))
print("关键性质：对所有 eps，下界 <= 精确值（Jensen 保证），且随 eps 增大仍稳定")
print("=" * 60)

# 变分下界随 p 的曲面（eps=1）
eps = 1.0
p_grid = np.linspace(0.1, 6, 300)
lb_grid = [lower_bound(eps, p) for p in p_grid]
Ie = I_exact(eps)
lb_opt, p_opt = best_lower(eps)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(p_grid, lb_grid, 'b-', lw=2)
axes[0].axhline(Ie, color='r', ls='--', label='精确值 I')
axes[0].axvline(p_opt, color='g', ls=':', label='最优 p')
axes[0].legend(); axes[0].set_title(r'Jensen 下界随 $p$ 变化 ($\epsilon=1$)'); axes[0].set_xlabel('p')
eps_grid = np.logspace(-1, 2, 40)
errs = []
for e in eps_grid:
    lb, _ = best_lower(e)
    errs.append(abs(lb-I_exact(e))/I_exact(e))
axes[1].semilogx(eps_grid, errs, 'o-', ms=3)
axes[1].set_title('变分下界的相对误差（全 eps 稳定）'); axes[1].set_xlabel(r'$\epsilon$')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_03_03_variational_integral.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
