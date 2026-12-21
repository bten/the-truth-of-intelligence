# -*- coding: utf-8 -*-
"""
生成扩散模型漫谈（六）：一般框架之ODE篇
参考：https://spaces.ac.cn/archives/9228
  - 前向 SDE 的边际分布满足 F-P 方程；在 F-P 中拆出 σ_t 就得到等价的前向 SDE；
  - 取 σ_t=0 得概率流 ODE，它是确定性变换，可与 flow 模型对接；
  - 线性漂移时概率流 ODE 与 DDIM 的连续形式完全一致。
运行：python ch10_ode_framework.py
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

rng = np.random.default_rng(8)
T = 1.0
n = 40000
dt = 1e-3
steps = int(T / dt)
v0 = 0.25                                    # p0 = N(0, 0.25)


def var_t(t):
    return v0 * np.exp(-2 * t) + (1 - np.exp(-2 * t))


def score(x, t):
    return -x / var_t(t)


print('=== 不同 σ_t 的等价前向 SDE（t=1，理论方差 %.4f）==='
      % var_t(1.0))
res = []
for sig in (0.0, 0.5, 1.0, np.sqrt(2)):
    x = np.sqrt(v0) * rng.normal(size=n)
    g2 = 2.0
    for k in range(steps):
        t = k * dt
        drift = -x - 0.5 * (g2 - sig ** 2) * score(x, t)
        x = x + drift * dt + sig * np.sqrt(dt) * rng.normal(size=n)
    res.append((sig, x.var()))
    print('  σ=%.3f 经验方差=%.4f 相对偏差=%.2e'
          % (sig, x.var(), abs(x.var() - var_t(1.0)) / var_t(1.0)))

# 反向：σ=0 的概率流 ODE，从 t=1 回到 t≈0
x = np.sqrt(var_t(1.0)) * rng.normal(size=n)
for k in range(steps):
    t = T - k * dt
    x = x + (x + score(x, t)) * dt          # dx/dt = -x - (-x/v) = x(1-1/v)；反向取负号
print('概率流 ODE 回到 t≈0 的方差: %.4f（理论 %.4f）' % (x.var(), v0))

# DDIM 连续形式与概率流 ODE 的等价性
print('=== 线性漂移下 ODE 与 DDIM 的一致性 ===')
abar = lambda t: np.cos(0.5 * np.pi * t) ** 2
bbar = lambda t: np.sin(0.5 * np.pi * t)
dabar = lambda t: -np.pi / 2 * np.sin(np.pi * t)
dbbar = lambda t: np.pi / 2 * np.cos(np.pi * t)
errs = []
for _ in range(200):
    t = rng.uniform(0.1, 0.9)
    x = rng.normal()
    e = rng.normal()                        # 当作 eps_theta
    f = dabar(t) / abar(t)
    g2 = 2 * abar(t) * bbar(t) * (dbbar(t) * abar(t) - bbar(t) * dabar(t)) / abar(t) ** 2
    v_ode = f * x + 0.5 * g2 * e / bbar(t)      # dx/dt = f x - g^2/2 * (-e/bbar)
    v_ddim = dabar(t) / abar(t) * x + abar(t) * \
        (dbbar(t) * abar(t) - bbar(t) * dabar(t)) / abar(t) ** 2 * e
    errs.append(abs(v_ode - v_ddim) / max(abs(v_ddim), 1e-6))
print('两种速度场的最大相对差: %.2e' % max(errs))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].bar([str(r[0]) for r in res], [r[1] for r in res], color='steelblue', alpha=0.8)
axes[0].axhline(var_t(1.0), color='crimson', ls='--', label='理论方差')
axes[0].set_xlabel(r'$\sigma_t$'); axes[0].set_ylabel('t=1 时的方差')
axes[0].set_title('(a) 不同 σ 的等价 SDE')
axes[0].legend(fontsize=8)
ts = np.linspace(0, 1, 200)
axes[1].plot(ts, [var_t(t) for t in ts])
axes[1].set_xlabel('t'); axes[1].set_ylabel('方差')
axes[1].set_title('(b) 前向 OU 过程的方差曲线')
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig('fig_05_10_ode_framework.png', dpi=150, bbox_inches='tight')
plt.close()
print('图片已保存: fig_05_10_ode_framework.png')
