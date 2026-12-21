"""
生成扩散模型漫谈（二十二）：信噪比与大图生成（上）
参考：https://spaces.ac.cn/archives/10047
  - SNR(t)=abar_t^2/bbar_t^2；s×s 平均池化把噪声方差压到 1/s^2，SNR 放大 s^2 倍。
  - 想让高分辨率模型"继承"低分辨率的学习效率，就要让池化后的 SNR 与低分辨率对齐：
        SNR_{w×h}(t) * s^2 = SNR_{w/s×h/s}(t)
    加上 abar^2+bbar^2=1，就能唯一解出高分辨率的 schedule。
  - 多尺度 Loss 等价于把每 s^2 个像素的残差先平均再平方，权重恰好是 1/s^2。
用余弦 schedule 与蒙特卡罗池化做数值核验。
运行：python ch10_snr_bigimg_upper.py
"""

import matplotlib
matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['axes.unicode_minus'] = False
RNG = np.random.default_rng(0)

ABAR = lambda t: np.cos(np.pi * t / 2)     # 余弦 schedule：abar^2+bbar^2=1
BBAR = lambda t: np.sin(np.pi * t / 2)
SNR = lambda t: (ABAR(t) / BBAR(t)) ** 2

# ---------- 1) 平均池化对噪声方差的压缩：std(D[eps]) = 1/s ----------
N = 400000
print('=== 1) 平均池化把噪声标准差压到 1/s，SNR 放大 s^2 ===')
for s in [2, 4, 8]:
    eps = RNG.standard_normal((N, s, s))
    pooled = eps.mean(axis=(1, 2))
    std = float(pooled.std())
    print(f'  s={s}: 实测 std={std:.5f} (理论 {1/s:.5f}), '
          f'SNR 放大 {1/std**2:.4f} 倍 (理论 {s**2})')

# ---------- 2) 由低分辨率 schedule 解出高分辨率 schedule ----------
print('=== 2) SNR 对齐得到的高分辨率 schedule ===')
print('   t     abar_L  bbar_L   SNR_L    abar_H  bbar_H  池化后SNR/SNR_L-1')
snr_check = []
for s in [2]:
    for t in [0.2, 0.35, 0.5, 0.7]:
        aL, bL = ABAR(t), BBAR(t)
        q = aL ** 2 / (s ** 2 * bL ** 2)          # 目标 SNR：SNR_H = SNR_L / s^2
        aH, bH = np.sqrt(q / (1 + q)), np.sqrt(1 / (1 + q))
        pooled_snr = s ** 2 * aH ** 2 / bH ** 2   # 池化后应还原成 SNR_L
        snr_check.append(abs(pooled_snr - aL ** 2 / bL ** 2) / (aL ** 2 / bL ** 2))
        print(f'  {t:.2f}  {aL:.4f}  {bL:.4f}  {aL**2/bL**2:7.4f}  '
              f'{aH:.4f}  {bH:.4f}   {abs(pooled_snr-aL**2/bL**2)/(aL**2/bL**2):.2e}')
print(f'  对齐残差的最大相对误差 = {max(snr_check):.2e}')

# ---------- 3) 直接沿用低分辨率 schedule 会看到"更简单"的样本 ----------
print('=== 3) 不做对齐：池化后 SNR 变成 s^2 倍，等价于低分辨率的另一个时刻 t\' ===')
for t in [0.2, 0.35, 0.5]:
    t_eff = (2 / np.pi) * np.arctan(np.tan(np.pi * t / 2) / 2.0)
    print(f'  t={t:.2f} -> t\'={t_eff:.4f} (Δt={t_eff-t:+.4f}), '
          f'SNR 偏差 {SNR(t_eff)/SNR(t):.4f} 倍')

# ---------- 4) 多尺度 Loss 的权重恰好是 1/s^2 ----------
print('=== 4) 多尺度 Loss：E||D[eps]||^2 / E||eps||^2 = 1/s^2 ===')
for s in [2, 4]:
    eps = RNG.standard_normal((200000, s, s))
    d = eps.mean(axis=(1, 2))
    ratio = float(np.mean(d ** 2) / np.mean(eps ** 2))
    print(f'  s={s}: 比值={ratio:.5f} (理论 {1/s**2:.5f}), '
          f'乘 s^2 后={ratio*s**2:.4f}')

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
tg = np.linspace(0.02, 0.98, 300)
s = 2
axes[0].semilogy(tg, SNR(tg), 'k-', lw=2, label='low-res $\\mathrm{SNR}_L(t)$')
axes[0].semilogy(tg, SNR(tg) / s ** 2, 'r--', lw=1.6,
                 label='aligned high-res $\\mathrm{SNR}_H(t)$')
axes[0].semilogy(tg, SNR(tg) * s ** 2, 'b:', lw=1.4,
                 label='direct reuse (pooled $\\times s^2$)')
axes[0].set_xlabel('$t$'); axes[0].set_ylabel('SNR')
axes[0].set_title('(a) schedule alignment at $s=2$')
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3, which='both')

ss = np.array([1, 2, 3, 4, 6, 8])
meas = []
for si in ss:
    eps = RNG.standard_normal((200000, int(si), int(si)))
    meas.append(1.0 / eps.mean(axis=(1, 2)).std() ** 2)
axes[1].loglog(ss, meas, 'o-', label='measured pooling SNR gain')
axes[1].loglog(ss, ss ** 2.0, 'k--', lw=1, label='$s^2$')
axes[1].set_xlabel('pooling size $s$'); axes[1].set_ylabel('SNR gain')
axes[1].set_title('(b) why the factor is $s^2$')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('fig_05_10_snr_bigimg_upper.png', dpi=150)
plt.close()
print('图片已保存: fig_05_10_snr_bigimg_upper.png')
