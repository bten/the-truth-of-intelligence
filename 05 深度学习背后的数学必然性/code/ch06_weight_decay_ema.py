"""
滑动平均视角下的权重衰减和学习率
参考：苏剑林《滑动平均视角下的权重衰减和学习率》
      https://spaces.ac.cn/archives/11459

核心结论：
  1) Weight Decay 更新 theta_t = (1-lambda*eta) theta_{t-1} + lambda*eta*(-u_t/lambda)
     是参数与"负更新量"的 EMA，记忆周期约为 O(1/(lambda*eta))。
  2) 常数 lambda, eta 下 AdamW 的 Weight RMS 收敛到 sqrt(eta/(2*lambda))；
     若 lambda=0，则 RMS^2 约以 sum(eta_i^2) 增长，即 O(eta*sqrt(t))。
  3) 若要求每个 Batch 的梯度权重相同，最优调度满足 e^{kappa_s}*eta_s = const，
     解为 eta_s = eta_max / sqrt(2*lambda_max*eta_max*s + 1)。

运行：python ch06_weight_decay_ema.py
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
N, T = 20000, 2000
BETA1, BETA2 = 0.9, 0.95
INIT_STD = 0.02


def simulate(lr_fn, wd_fn, T=T):
    """N 维独立坐标上的 AdamW 模拟（平均场近似成立）。"""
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
        eta, wd = lr_fn(t), wd_fn(t)
        w = w - eta * (m_hat / (np.sqrt(v_hat) + 1e-8) + wd * w)
        rms[t] = np.sqrt(np.mean(w ** 2))
    return rms


def memory_kernel(beta1, beta3, s):
    return beta3 ** s - beta1 ** s


# ---------- 图1：记忆核与记忆周期 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
s = np.arange(0, 20000)
for lr_wd, color in [(5e-4, 'tab:blue'), (1e-3, 'tab:orange'), (2e-3, 'tab:green')]:
    k = memory_kernel(BETA1, 1 - lr_wd, s)
    axes[0].plot(s, k, color=color, label=f'$\\lambda\\eta$={lr_wd:g}')
axes[0].set_xlabel('距离当前步数 $s$')
axes[0].set_ylabel(r'梯度权重 $\propto \beta_3^s-\beta_1^s$')
axes[0].set_title('(a) 记忆核：越远权重越小')
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[0].set_yscale('log')

periods, preds = [], []
for lr_wd in [2e-4, 5e-4, 1e-3, 2e-3, 4e-3]:
    k = memory_kernel(BETA1, 1 - lr_wd, s)
    c = 0.05 * k.max()
    idx = np.where(k >= c)[0][-1]
    periods.append(idx)
    preds.append(-np.log(c) / lr_wd)
axes[1].loglog([2e-4, 5e-4, 1e-3, 2e-3, 4e-3], periods, 'o-', label='实测记忆周期')
axes[1].loglog([2e-4, 5e-4, 1e-3, 2e-3, 4e-3], preds, 's--', label=r'$-\log c/(\lambda\eta)$')
axes[1].set_xlabel(r'$\lambda\eta$')
axes[1].set_ylabel('步数')
axes[1].set_title(r'(b) 记忆周期 $\propto 1/(\lambda\eta)$')
axes[1].legend()
axes[1].grid(alpha=0.3, which='both')

# ---------- 图2：Weight RMS 轨迹 ----------
eta0, wd0 = 1e-2, 0.1
rms_const = simulate(lambda t: eta0, lambda t: wd0)
theory_const = np.sqrt(eta0 / (2 * wd0))
rms_nowd = simulate(lambda t: 1e-3, lambda t: 0.0)
theory_nowd = np.sqrt(INIT_STD ** 2 + np.arange(1, T + 1) * 1e-6)

axes[2].plot(rms_const, label=r'常数 $\eta,\lambda$：模拟', color='tab:blue')
axes[2].axhline(theory_const, ls='--', color='tab:blue',
                label=r'理论 $\sqrt{\eta/(2\lambda)}$')
axes[2].plot(rms_nowd, label=r'$\lambda=0$：模拟', color='tab:red')
axes[2].plot(theory_nowd, ls='--', color='tab:red',
             label=r'$\sqrt{\|\theta_0\|^2+\sum\eta_i^2}$')
axes[2].set_xlabel('训练步数 $t$')
axes[2].set_ylabel('Weight RMS')
axes[2].set_title('(c) WD 把 RMS 锁在常数，$\\lambda=0$ 则膨胀')
axes[2].legend(fontsize=8)
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_05_06_weight_decay_ema.png', dpi=150)
plt.close()

# ---------- 最优调度：e^{kappa_s} eta_s = const ----------
eta_max, lam_max = 1e-2, 0.1
steps = np.arange(1, T + 1)
eta_s = eta_max / np.sqrt(2 * lam_max * eta_max * steps + 1)
lam_s = lam_max / np.sqrt(2 * lam_max * eta_max * steps + 1)
kappa = np.cumsum(eta_s * lam_s)
w_sched = np.exp(kappa - kappa[0]) * eta_s
kappa_c = np.cumsum(np.full(T, 1e-2 * 0.1))
w_const = np.exp(kappa_c - kappa_c[0]) * 1e-2

rms_opt = simulate(lambda t: eta_s[t], lambda t: lam_s[t])
rms_lin = simulate(lambda t: eta_max / (lam_max * eta_max * t + 1),
                   lambda t: lam_max)

# ---------- 输出关键数字 ----------
print('=== 记忆周期 ===')
for lr_wd in [2e-4, 5e-4, 1e-3, 2e-3, 4e-3]:
    k = memory_kernel(BETA1, 1 - lr_wd, s)
    c = 0.05 * k.max()
    idx = np.where(k >= c)[0][-1]
    print(f'  lambda*eta={lr_wd:g}: 实测 {idx:4d}, 预测 {-np.log(c)/lr_wd:7.1f}')
print('=== Weight RMS ===')
print(f'  常数调度: 末步模拟 {rms_const[-1]:.4f}, 理论 sqrt(eta/(2*lambda)) {theory_const:.4f}')
print(f'  lambda=0 : 末步模拟 {rms_nowd[-1]:.4f}, 理论 {theory_nowd[-1]:.4f}')
print('=== 最优调度 ===')
print(f'  反平方根调度: e^kappa*eta 的相对标准差 {w_sched.std()/w_sched.mean():.2e}')
print(f'  常数调度    : e^kappa*eta 的相对标准差 {w_const.std()/w_const.mean():.2e}')
print(f'  反平方根调度: 末步 Weight RMS {rms_opt[-1]:.4f}')
print(f'  线性倒数调度: 末步 Weight RMS {rms_lin[-1]:.4f}')
print('图片已保存: fig_05_06_weight_decay_ema.png')
