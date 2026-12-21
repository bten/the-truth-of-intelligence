"""验证 PyWavelets (pywt) 的数学核心：小波的多分辨率分析与时频不确定性。

傅里叶变换只有频率、没有时间定位；海森堡时频不确定性
    σ_t · σ_ω ≥ 1/2
迫使"既要时间定位又要频率定位"的基函数必须是可伸缩平移的小波。

本脚本纯 NumPy 验证（不依赖 pywt，手写 Haar 与 Morlet）：
1. Haar 离散小波变换：把信号分解为逼近系数 cA（低频）与细节系数 cD（高频），
   验证完美重构 ||x - x_recon|| ≈ 0（正交多分辨率分析的必然结果）。
2. 时频局部化：在含两个瞬态突变的信号上，短时傅里叶(固定窗)无法同时定位两个
   突变的时点，而小波用可变窗（尺度）可同时定位——"_scale 越小时间越准、频率越糊"。
3. Morlet 小波的 σ_t·σ_ω 数值积分，验证逼近不确定性下界 1/2。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(3)

# ---------- 1. Haar 小波：分解 / 重构 / 完美重构 ----------
def haar_decompose(x):
    n = len(x) // 2
    a = (x[0::2] + x[1::2]) / np.sqrt(2)
    d = (x[0::2] - x[1::2]) / np.sqrt(2)
    return a, d

def haar_reconstruct(a, d):
    x = np.empty(2 * len(a))
    x[0::2] = (a + d) / np.sqrt(2)
    x[1::2] = (a - d) / np.sqrt(2)
    return x

x = rng.normal(0, 1, 1024)
levels = []
cur = x.copy()
for _ in range(6):
    cur, d = haar_decompose(cur)
    levels.append(d)
recon = cur.copy()
for d in reversed(levels):
    recon = haar_reconstruct(recon, d)
err = np.abs(x - recon).max()
energy = np.sum(x ** 2)
retained = np.sum(cur ** 2) + sum(np.sum(d ** 2) for d in levels)
print(f"Haar 6 层完美重构最大误差 = {err:.2e}")
print(f"能量守恒: 原信号 {energy:.4f} vs 分解系数 {retained:.4f}, 相对误差 {abs(energy-retained)/energy:.2e}")

# ---------- 2. 时频局部化：两个瞬态突变 ----------
N = 512
t = np.linspace(0, 1, N)
sig = np.sin(2 * np.pi * 5 * t)                 # 5Hz 正弦
sig[120:130] += 2.5 * np.hanning(10)            # t≈0.24 处高频瞬态
sig[380:386] += 2.0 * np.hanning(6)             # t≈0.75 处更短瞬态

# 短时傅里叶（固定窗 64 点）
win = 64
hop = 4
stft = []
freqs = np.fft.rfftfreq(win, d=1.0 / N)
for s in range(0, N - win, hop):
    stft.append(np.abs(np.fft.rfft(sig[s:s + win] * np.hanning(win))))
stft = np.array(stft).T

# Haar 多层逼近：逐层滤去高频细节，观察信号逐步平滑（多分辨率分析）
approximations = [sig.copy()]
cur = sig.copy()
for _ in range(4):
    cur, _ = haar_decompose(cur)
    # 逐级上采样回原长度（Haar 逆变换的逼近分支）
    up = cur.copy()
    while len(up) < N:
        up = np.repeat(up, 2)
    approximations.append(up[:N])

# 高频瞬态在逐层平滑中何处消失：比较原信号与各层逼近的能量差
for lvl in [1, 2]:
    diff = np.abs(sig - approximations[lvl])
    top = np.argsort(diff)[-20:]
    t_lo, t_hi = top.min() / N, top.max() / N
    print(f"平滑掉第{lvl}层细节后, 差异最大的 20 点落在 t∈[{t_lo:.3f},{t_hi:.3f}]（突变真实位置 0.234 / 0.746）")

# ---------- 3. Morlet 小波的海森堡不确定性 ----------
# ψ(t) ∝ exp(-t²/(2σ_t²)) · exp(i ω0 t)，取 ω0=6 使 Admisible 近似成立
sigma_t = 1.0
omega0 = 6.0
tg = np.linspace(-12, 12, 20001)
psi = np.exp(-tg ** 2 / (2 * sigma_t ** 2)) * np.exp(1j * omega0 * tg)
psi /= np.sqrt(np.trapezoid(np.abs(psi) ** 2, tg))     # 归一化

# 时间方差（以 |ψ|² 为概率密度）
p_t = np.abs(psi) ** 2
mu_t = np.trapezoid(tg * p_t, tg)
var_t = np.trapezoid((tg - mu_t) ** 2 * p_t, tg)

# 频率方差（傅里叶模方为密度）
wg = np.fft.fftshift(np.fft.fftfreq(len(tg), d=tg[1] - tg[0])) * 2 * np.pi
psif = np.fft.fftshift(np.fft.fft(psi))
p_w = np.abs(psif) ** 2
p_w /= np.trapezoid(p_w, wg)
mu_w = np.trapezoid(wg * p_w, wg)
var_w = np.trapezoid((wg - mu_w) ** 2 * p_w, wg)
product = np.sqrt(var_t * var_w)
print(f"Morlet 小波 σ_t={np.sqrt(var_t):.4f}, σ_ω={np.sqrt(var_w):.4f}")
print(f"σ_t·σ_ω = {product:.4f}  (海森堡下界 1/2 = 0.5)")

# ---------- 可视化 ----------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

ax = axes[0]
ax.plot(t, sig, lw=1)
ax.axvline(120 / N, color='r', ls='--', alpha=0.5)
ax.axvline(380 / N, color='r', ls='--', alpha=0.5)
ax.set_title('含两个瞬态突变的信号'); ax.grid(alpha=0.3)

ax = axes[1]
im = ax.imshow(stft, origin='lower', aspect='auto', cmap='magma',
               extent=[0, 1, freqs[0], freqs[-1]])
ax.set_title('短时傅里叶（固定窗 64）：时间-频率模糊')
ax.set_xlabel('时间 t'); ax.set_ylabel('频率 Hz')
plt.colorbar(im, ax=ax, fraction=0.046)

ax = axes[2]
ax.plot(t, sig, lw=1, color='gray', alpha=0.6, label='原信号')
ax.plot(t, approximations[1], lw=1.5, label='平滑掉第1层细节')
ax.plot(t, approximations[2], lw=1.5, label='平滑掉第2层细节')
ax.set_title('Haar 多分辨率：逐层滤去高频')
ax.set_xlabel('时间 t'); ax.legend(fontsize=9); ax.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_00_02_wavelet_timefreq.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"\n配图已保存: {out}")
