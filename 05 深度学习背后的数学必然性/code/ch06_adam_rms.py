"""
Adam 的 Update RMS 与 Weight RMS：平均场闭式解
参考：苏剑林《为什么Adam的Update RMS是0.2？》
      https://spaces.ac.cn/archives/11267
      苏剑林《AdamW的Weight RMS的渐近估计（上）》
      https://spaces.ac.cn/archives/11307

核心结论（t→∞，eps→0，记 s=||mu||^2/||sigma||^2 为梯度信噪比）：
  Update RMS:
      ||u_t||_RMS^2 ≈ (s + (1-beta1)/(1+beta1)) / (s + 1)
      mu=0 时退化为 sqrt((1-beta1)/(1+beta1))，
      beta1=0.9 给出 0.2294 —— 这正是 Muon 对齐 Adam 的 0.2 的来源。

  Weight RMS（AdamW，常数 eta, lambda，beta3=1-eta*lambda）：
      ||theta_t||_RMS^2 ≈ beta3^(2t)||theta_0||_RMS^2
          + (1-beta3^t)^2 * [ s + (1-beta3)(1+beta3^t)/(2(1-beta3^t)) ]
            / (lambda^2 (s+1))
      mu=0, t→∞ 时退化为 sqrt(eta/(2lambda))。

运行：python ch06_adam_rms.py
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

RNG = np.random.default_rng(7)
N = 20000
T = 4000
BETA2 = 0.95
ETA = 1e-3
WD = 0.1


def update_rms_theory(beta1, snr):
    """平均场公式 (7)：||u||_RMS^2 的近似。"""
    return np.sqrt((snr + (1 - beta1) / (1 + beta1)) / (snr + 1))


def simulate_adam(beta1, snr, eta=ETA, wd=WD, T=T, N=N, seed=0):
    rng = np.random.default_rng(seed)
    sigma = 1.0
    mu = np.sqrt(snr) * sigma  # 每个坐标的梯度均值相同
    theta = rng.standard_normal(N) * 0.1
    m = np.zeros(N)
    v = np.zeros(N)
    u_rms_hist = []
    w_rms_hist = []
    for t in range(1, T + 1):
        g = mu + sigma * rng.standard_normal(N)
        m = beta1 * m + (1 - beta1) * g
        v = BETA2 * v + (1 - BETA2) * g ** 2
        u = m / np.sqrt(v)
        theta = theta - eta * (u + wd * theta)
        if t > 1000:  # 跳过暖机
            u_rms_hist.append(np.sqrt(np.mean(u ** 2)))
        w_rms_hist.append(np.sqrt(np.mean(theta ** 2)))
    return np.mean(u_rms_hist), np.array(w_rms_hist)


# ---------- 1) Update RMS：随 beta1 变化 ----------
beta1_list = [0.0, 0.5, 0.8, 0.9, 0.95, 0.99]
print('=== Update RMS（mu=0 纯噪声） ===')
print(f"{'beta1':>6} {'实测':>10} {'理论':>10}")
meas_u, theo_u = [], []
for b1 in beta1_list:
    r, _ = simulate_adam(b1, snr=0.0, T=1500, N=5000, seed=int(b1 * 1000) + 1)
    meas_u.append(r)
    theo_u.append(update_rms_theory(b1, 0.0))
    print(f"{b1:>6.2f} {r:>10.4f} {theo_u[-1]:>10.4f}")

# ---------- 2) Update RMS：随信噪比变化 ----------
snr_list = [0.0, 0.05, 0.2, 0.5, 1.0, 2.0]
print('\n=== Update RMS（beta1=0.9，不同信噪比） ===')
print(f"{'SNR':>6} {'实测':>10} {'理论':>10}")
meas_u_snr, theo_u_snr = [], []
for s in snr_list:
    r, _ = simulate_adam(0.9, snr=s, T=1500, N=5000, seed=int(s * 100) + 11)
    meas_u_snr.append(r)
    theo_u_snr.append(update_rms_theory(0.9, s))
    print(f"{s:>6.2f} {r:>10.4f} {theo_u_snr[-1]:>10.4f}")

# ---------- 3) Weight RMS 轨迹（mu=0） ----------
beta1 = 0.9
_, w_hist = simulate_adam(beta1, snr=0.0, T=T, N=N, seed=3)
beta3 = 1 - ETA * WD
t = np.arange(1, T + 1)
w0_rms2 = np.mean((np.random.default_rng(3).standard_normal(N) * 0.1) ** 2)
w_theory = np.sqrt(
    beta3 ** (2 * t) * w0_rms2
    + (1 - beta3 ** t) ** 2 * (0.0 + (1 - beta3) * (1 + beta3 ** t) / (2 * (1 - beta3 ** t))) / (WD ** 2)
)
steady = np.sqrt(ETA / (2 * WD))
print(f"\n=== Weight RMS（eta={ETA}, lambda={WD}） ===")
print(f"稳态理论 sqrt(eta/(2lambda)) = {steady:.4f}")
print(f"末步实测 {w_hist[-1]:.4f}，末步理论 {w_theory[-1]:.4f}")
print(f"全程最大相对偏差 {np.max(np.abs(w_hist - w_theory) / w_theory):.4%}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ax.plot(beta1_list, theo_u, 'o-', label='平均场理论')
ax.plot(beta1_list, meas_u, 's--', label='Adam 模拟')
ax.set_xlabel(r'$\beta_1$')
ax.set_ylabel('Update RMS')
ax.set_title('Update RMS 随 $\\beta_1$ 变化（纯噪声）')
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(t, w_hist, lw=1.2, label='模拟 Weight RMS')
ax.plot(t, w_theory, '--', lw=1.6, label='平均场理论')
ax.axhline(steady, color='tab:green', ls=':', label=r'稳态 $\sqrt{\eta/(2\lambda)}$')
ax.set_xlabel('步数')
ax.set_ylabel('Weight RMS')
ax.set_title('AdamW 的 Weight RMS 轨迹')
ax.legend(fontsize=9)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_05_06_adam_rms.png', dpi=150)
print('\n图已保存：fig_05_06_adam_rms.png')
