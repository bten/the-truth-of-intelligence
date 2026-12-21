# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：力的无穷分解与格林函数法
复现 archives/3092 的核心思想：把变力 f(t) 离散成无数无穷小时段内的恒力（冲力），
每个冲力产生响应，叠加-取极限得格林函数（冲激响应）卷积解。
以一阶 ODE  x'(t)+x(t)=f(t), x(0)=0 为例：
  冲激响应 G(t)=e^{-t}θ(t)，  解 x(t)=∫_0^t e^{-(t-s)} f(s) ds。
同时对比二阶受迫振子，展示"离散冲量叠加 → 连续卷积"的收敛。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

T = 8.0
dt = 0.005
t = np.arange(0, T, dt)
f = np.sin(t) + 0.5*np.cos(2*t)   # 变力

# 解析卷积解：x(t)=∫_0^t e^{-(t-s)}f(s)ds（数值积分）
x_conv = np.zeros_like(t)
for i in range(1, len(t)):
    # 递推：x_{i} = e^{-dt} x_{i-1} + f_{i-1}·dt（一阶 ODE 精确离散）
    x_conv[i] = np.exp(-dt)*x_conv[i-1] + f[i-1]*dt

# 离散冲量叠加：把 f 分成 N 个矩形脉冲，各自响应 e^{-(t-tk)}·f(tk)·Δ
def impulse_stack(n_pulses):
    xs = np.zeros_like(t)
    idx = np.linspace(0, len(t)-1, n_pulses+1).astype(int)
    for k in range(n_pulses):
        tk = t[idx[k]]
        ak = f[idx[k]] * (idx[k+1]-idx[k])*dt   # 脉冲面积
        mask = t >= tk
        xs[mask] += ak*np.exp(-(t[mask]-tk))
    return xs

x_coarse = impulse_stack(30)
x_fine = impulse_stack(300)
print("=" * 62)
print("格林函数法：x'(t)+x(t)=f(t), x(0)=0")
print("  冲激响应 G(t)=e^{-t}θ(t)；卷积解 x(t)=∫₀ᵗ e^{-(t-s)}f(s)ds")
for name, xs in [('30 个冲量', x_coarse), ('300 个冲量', x_fine)]:
    err = np.max(np.abs(xs - x_conv))
    print("  %s 叠加的最大误差 = %.5f" % (name, err))
print("  → 冲量数越多，离散叠加越逼近连续卷积解（离散极限=连续）")

# 冲激响应归一性：∫_0^∞ e^{-t}dt = 1
G = np.exp(-t)
print("  ∫G(t)dt ≈ %.6f（理论 1）" % np.trapezoid(G, t))

# --- 可视化 ---
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].plot(t, f, color='tab:orange', lw=1.2)
axes[0].set_xlabel('t'); axes[0].set_title('变力 f(t)=sin t+0.5cos2t')

axes[1].plot(t, G, color='tab:blue', lw=1.2)
axes[1].set_xlabel('t'); axes[1].set_title('格林函数（冲激响应）G(t)=e⁻ᵗθ(t)')

axes[2].plot(t, x_conv, 'k-', lw=2, label='卷积解')
axes[2].plot(t, x_coarse, '--', color='tab:red', lw=1, label='30 冲量')
axes[2].plot(t, x_fine, ':', color='tab:green', lw=1.5, label='300 冲量')
axes[2].set_xlabel('t'); axes[2].set_title('冲量叠加 → 卷积解'); axes[2].legend(fontsize=8)

plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_06_green_function_ode.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
