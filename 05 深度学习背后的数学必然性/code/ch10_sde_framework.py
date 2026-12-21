# -*- coding: utf-8 -*-
"""
生成扩散模型漫谈（五）：一般框架之SDE篇
参考：https://spaces.ac.cn/archives/9209
  - 前向 SDE dx=f dt+g dw，反向 SDE dx=[f-g^2∇log p_t]dt+g dw；
  - ∇log p_t 用条件得分匹配学习：min E||s_θ(x_t,t)-∇log p_t(x_t|x0)||^2；
  - 用 OU 过程核验反向 SDE 能还原 p_0，并核验线性模型的最小二乘解。
运行：python ch10_sde_framework.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(9)
v0 = 0.25
T = 1.0


def var_t(t):
    return v0 * np.exp(-2 * t) + (1 - np.exp(-2 * t))


def score(x, t):
    return -x / var_t(t)


print('=== 反向 SDE 还原 p_0（理论方差 %.4f）===' % v0)
print('  步数    经验方差   相对偏差')
for nsteps in (100, 400, 1600):
    dt = T / nsteps
    n = 100000
    x = np.sqrt(var_t(T)) * rng.normal(size=n)
    for k in range(nsteps):
        t = T - k * dt
        x = x + (x + 2 * score(x, t)) * dt + np.sqrt(2 * dt) * rng.normal(size=n)
    print('  %4d    %.4f     %.2e'
          % (nsteps, x.var(), abs(x.var() - v0) / v0))

# 条件得分匹配：线性模型 s_θ=a(t)x，最小二乘解应与 -1/v_t 一致
print('=== 条件得分匹配（每个 t 上 40000 个样本）===')
errs = []
for t in (0.1, 0.3, 0.5, 0.8):
    n = 40000
    xt = np.sqrt(var_t(t)) * rng.normal(size=n)
    target = -xt / var_t(t)                 # ∇log p_t(x_t|x0) 的均值形式
    slope = np.sum(xt * target) / np.sum(xt ** 2)
    errs.append(abs(slope + 1 / var_t(t)) / (1 / var_t(t)))
    print('  t=%.1f 拟合斜率=%.4f，理论=%.4f' % (t, slope, -1 / var_t(t)))
print('最大相对误差: %.2e' % max(errs))

# 得分匹配损失的蒙特卡洛估计：最优值 = E||target||^2 - E||true score||^2
t = 0.5
n = 200000
x0 = np.sqrt(v0) * rng.normal(size=n)
xt = x0 * np.exp(-t) + np.sqrt(1 - np.exp(-2 * t)) * rng.normal(size=n)
cond_score = -(xt - x0 * np.exp(-t)) / (1 - np.exp(-2 * t))
loss_opt = np.mean((cond_score - score(xt, t)) ** 2)
gap = np.mean(cond_score ** 2) - np.mean(score(xt, t) ** 2)
print('t=0.5：条件得分匹配最优损失 %.4f，与理论差 √ 的两项之差 %.4f'
      % (loss_opt, gap))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ts = np.linspace(0, 1, 200)
axes[0].plot(ts, [var_t(t) for t in ts])
axes[0].set_xlabel('t'); axes[0].set_ylabel('方差')
axes[0].set_title('(a) 前向 OU 的方差轨迹')
axes[0].grid(alpha=0.3)
grid = np.linspace(-3, 3, 300)
for t in (0.2, 0.5, 1.0):
    axes[1].plot(grid, np.exp(-0.5 * grid ** 2 / var_t(t)) / np.sqrt(2 * np.pi * var_t(t)),
                 label='t=%.1f' % t)
axes[1].set_xlabel('x'); axes[1].set_ylabel('$p_t(x)$')
axes[1].set_title('(b) 边际分布随 t 变宽')
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig('fig_05_10_sde_framework.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_sde_framework.png')
