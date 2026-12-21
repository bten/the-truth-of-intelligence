"""
AdamW的Weight RMS的渐近估计（下）：动态学习率与权重衰减
参考：苏剑林《AdamW的Weight RMS的渐近估计（下）》
      https://spaces.ac.cn/archives/11404

结论：
  theta_t ~= e^{-kappa_t}(theta_0 - sum_i e^{kappa_i} eta_i u_i),
  kappa_t = sum_i eta_i lambda_i。
  于是
    ||theta_t||_RMS^2 ~= e^{-2 kappa_t}||theta_0||^2
                         + e^{-2 kappa_t} sum_j e^{2 kappa_j} eta_j^2
  在缓变近似下可写成
    ||theta_t||_RMS^2 ~= e^{-2 kappa_t}||theta_0||^2
                         + (1-e^{-2 kappa_t}) * nu_t/(2 kappa_t),
  其中 nu_t = int_0^t eta_s^2 ds。

线性 / Cosine / WSD 三种调度的 kappa_t、nu_t 都有闭式积分。

运行：python ch06_weight_rms_dynamic.py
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

RNG = np.random.default_rng(0)
N, T = 20000, 4000
BETA1, BETA2 = 0.9, 0.95
INIT_STD = 0.1
LR_MAX, LR_MIN, WD = 1e-3, 1e-4, 0.1

steps = np.arange(T)


def schedules(kind):
    if kind == 'linear':
        eta = LR_MAX + (LR_MIN - LR_MAX) * steps / T
        kappa = WD * (LR_MAX + LR_MIN) * (steps + 1) / 2
        nu = (LR_MAX ** 2 + LR_MAX * LR_MIN + LR_MIN ** 2) * (steps + 1) / 3
    elif kind == 'cosine':
        eta = LR_MAX + (LR_MIN - LR_MAX) * (1 + np.cos(steps / T * np.pi)) / 2
        kappa = WD * (LR_MAX + LR_MIN) * (steps + 1) / 2
        nu = (3 * LR_MIN ** 2 + 2 * LR_MIN * LR_MAX
              + 3 * LR_MAX ** 2) * (steps + 1) / 8
    else:  # WSD: 10% warmup, 70% stable, 20% decay
        t1, t2, t = 0.1 * T, 0.8 * T, T
        eta = np.empty(T)
        for i, s in enumerate(steps):
            if s <= t1:
                eta[i] = s / t1 * LR_MAX
            elif s <= t2:
                eta[i] = LR_MAX
            else:
                eta[i] = (t - s) / (t - t2) * LR_MAX
        kappa = WD * LR_MAX * (steps + 1 + t2 - t1) / 2
        nu = LR_MAX ** 2 * (steps + 1 + 2 * t2 - 2 * t1) / 3
    return eta, kappa, nu


def simulate(eta):
    m = np.zeros(N)
    v = np.zeros(N)
    w = RNG.normal(0.0, INIT_STD, size=N)
    rms = np.empty(T)
    for t in range(T):
        g = RNG.normal(0.0, 1.0, size=N)
        m = BETA1 * m + (1 - BETA1) * g
        v = BETA2 * v + (1 - BETA2) * g ** 2
        m_hat = m / (1 - BETA1 ** (t + 1))
        v_hat = v / (1 - BETA2 ** (t + 1))
        w = w - eta[t] * (m_hat / (np.sqrt(v_hat) + 1e-8) + WD * w)
        rms[t] = np.sqrt(np.mean(w ** 2))
    return rms


results = {}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
for kind, color in [('linear', 'tab:blue'), ('cosine', 'tab:orange'), ('wsd', 'tab:green')]:
    eta, kappa, nu = schedules(kind)
    rms = simulate(eta)
    exact = np.sqrt(np.exp(-2 * kappa) * INIT_STD ** 2
                    + np.exp(-2 * kappa) * np.cumsum(np.exp(2 * kappa) * eta ** 2))
    meanfield = np.sqrt(np.exp(-2 * kappa) * INIT_STD ** 2
                        + (1 - np.exp(-2 * kappa)) * nu / (2 * kappa))
    results[kind] = (rms, exact, meanfield)
    axes[0].plot(rms, color=color, label=f'{kind} 模拟')
    axes[0].plot(exact, '--', color=color, label=f'{kind} 级数近似')
    axes[1].bar([kind], [rms[-1]], width=0.4, color=color, alpha=0.5)
    axes[1].bar([kind], [exact[-1]], width=0.25, color=color)
    axes[1].plot([kind], [meanfield[-1]], 'k*', ms=12)

axes[0].set_xlabel('训练步数 $t$')
axes[0].set_ylabel('Weight RMS')
axes[0].set_title('(a) 三种调度的 Weight RMS 轨迹')
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)
axes[1].set_ylabel('末步 Weight RMS')
axes[1].set_title('(b) 模拟(浅) / 级数近似(深) / 平均场(星)')
axes[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_05_06_weight_rms_dynamic.png', dpi=150)
plt.close()

print('=== 末步 Weight RMS ===')
for kind in ['linear', 'cosine', 'wsd']:
    rms, exact, meanfield = results[kind]
    print(f'  {kind:6s}: 模拟 {rms[-1]:.5f}, 级数 {exact[-1]:.5f} '
          f'(相对误差 {abs(exact[-1]-rms[-1])/rms[-1]:.2%}), '
          f'平均场 {meanfield[-1]:.5f} (相对误差 {abs(meanfield[-1]-rms[-1])/rms[-1]:.2%})')
print('图片已保存: fig_05_06_weight_rms_dynamic.png')
