# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：采样定理——有限个点构建出整个函数
复现科学空间《采样定理：有限个点构建出整个函数》(archives/3266)：
带限信号 f(t)（频域支撑于 [-W,W]）可由间隔 Δt<=π/W 的采样点经 sinc 插值精确重建：
  f(t) = Σ_n f(nΔt) sinc((t-nΔt)/Δt)
用周期为 T 的三个整数倍频率分量构造严格带限信号，验证：
Nyquist 率以上采样 -> 重建误差 ~1e-13；欠采样 -> 混叠误差显著。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3266)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 周期 T=1 的严格带限信号：频率为整数 k 倍基频，最高 k_max=8
T = 1.0
harmonics = [(3, 1.0, 0.2), (6, 0.6, 1.1), (8, 0.3, 2.3)]  # (k, 幅值, 相位)
k_max = max(k for k, _, _ in harmonics)
f_max = k_max/T

def signal(t):
    return sum(A*np.sin(2*np.pi*k*t/T + ph) for k, A, ph in harmonics)

tt = np.linspace(0, T, 2000)
y_true = signal(tt)

def reconstruct(dt):
    """用间隔 dt 的样本 + sinc 插值在整周期上重建（含周期延拓的样本）"""
    m = int(round(T/dt))
    nodes = np.arange(-10*m, 11*m+1)*dt  # 大范围周期延拓，逼近无穷 sinc 求和
    vals = signal(nodes)
    out = np.zeros_like(tt)
    for n, v in zip(nodes, vals):
        out += v*np.sinc((tt-n)/dt)      # numpy sinc=sin(πu)/(πu)
    return out, nodes

# Nyquist 间隔 Δt = 1/(2 f_max)
dt_nyq = 1/(2*f_max)
y_nyq, nodes_nyq = reconstruct(dt_nyq/1.5)      # 略高于 Nyquist 率（严格过采样）
err_nyq = np.abs(y_nyq - y_true).max()
y_os, _ = reconstruct(dt_nyq/3)                 # 3 倍过采样
err_os = np.abs(y_os - y_true).max()
y_us, nodes_us = reconstruct(dt_nyq*2.2)        # 欠采样 -> 混叠
err_us = np.abs(y_us - y_true).max()

print("=" * 60)
print("最高频率 k_max=%d (f_max=%.1f Hz)，Nyquist 间隔=1/(2f_max)=%.5f s" % (k_max, f_max, dt_nyq))
print("  过采样 (dt=Δ_N/1.5) 重建最大误差 = %.2e" % err_nyq)
print("  3 倍过采样         重建最大误差 = %.2e" % err_os)
print("  欠采样 (dt=2.2Δ_N) 混叠最大误差 = %.4f" % err_us)
print("  一个周期内采样点数(过采样) ≈ %d" % int(round(T/(dt_nyq/1.5))))

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].plot(tt, y_true, 'k-', lw=2, label='真实信号')
axes[0].plot(nodes_nyq[(nodes_nyq>=0)&(nodes_nyq<=T)], signal(nodes_nyq[(nodes_nyq>=0)&(nodes_nyq<=T)]), 'ro', ms=4, label='采样点')
axes[0].legend(); axes[0].set_title('带限周期信号与采样点')
axes[1].plot(tt, y_true, 'k-', lw=2, label='真实')
axes[1].plot(tt, y_nyq, 'b--', lw=1.5, label='sinc 重建')
axes[1].legend(); axes[1].set_title(r'过采样重建 误差 %.1e' % err_nyq)
axes[2].plot(tt, y_true, 'k-', lw=2, label='真实')
axes[2].plot(tt, y_us, 'r--', lw=1.5, label='欠采样重建')
axes[2].legend(); axes[2].set_title(r'欠采样混叠 误差 %.3f' % err_us)
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_06_sampling_theorem.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
