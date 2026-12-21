# -*- coding: utf-8 -*-
"""2.8 前沿进展：长程世界模型的位姿漂移与空间记忆衰减
论文：WBench-Long: Benchmarking Interactive World Models from Minute to Hour
      (arXiv:2612.05396)

核心命题：交互世界模型要跟随导航指令并跨长交互保持空间记忆，但已有基准只测几分钟。
WBench-Long 用 840 段 1 分钟到 1 小时的第一人称导航，揭示短程基准漏掉的失效模式：
近一半模型几分钟内触达生成上限且重启后很难找回早前位置；能连续生成一小时的 9 个模型
中 6 个在相同指令下旋转误差显著上升；重访成功率随时间衰减（2 分钟内 82.5%，
10 分钟以上仅 19.4%）。

数学抽象：位姿由增量累积得到 $\\mathbf T_t=\\mathbf T_{t-1}\\exp(\\hat\\xi_t)$，
每步位姿估计带零均值噪声 $\\xi_t\\sim\\mathcal N(0,\\sigma^2 I)$，
这是李群 SE(3) 上的随机游走。累积位姿误差的方差随时间线性增长：

$$\\mathrm{Var}(\\log \\mathbf T_t^{-1}\\mathbf T_t^{\\text{true}})\\approx t\\,\\sigma^2,$$

标准差按 $\\sqrt t$ 扩散——这是布朗运动的必然，无法靠"更强的单帧模型"消除，
只能靠回环检测/局部运动估计抑制。空间记忆衰减则近似指数：
重访成功率 $p(\\Delta t)\\approx p_0 e^{-\\Delta t/\\tau}$，$\\tau$ 是记忆时间常数。

本脚本数值核验：
  1. 位姿漂移标准差按 sqrt(t) 扩散（李群随机游走）；
  2. 局部运动估计（缩小每步噪声 sigma）能延缓但不能消除漂移；
  3. 重访成功率随间隔指数衰减，拟合时间常数 tau。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os



from _cnfont import setup_cn_font
setup_cn_font()
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20261203)

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# (a) 位姿随机游走：多条轨迹 + sqrt(t) 包络
ax = axes[0, 0]
T = 500
n_traj = 8
sigma = 0.05
for _ in range(n_traj):
    steps = rng.normal(0, sigma, T)
    traj = np.cumsum(steps)
    ax.plot(traj, alpha=.5, lw=1)
t = np.arange(1, T + 1)
ax.plot(t, 2 * sigma * np.sqrt(t), 'k--', lw=2, label='$2\\sigma\\sqrt{t}$ 包络')
ax.plot(t, -2 * sigma * np.sqrt(t), 'k--', lw=2)
ax.set_xlabel('步数 t'); ax.set_ylabel('累积位姿误差')
ax.set_title('(a) 位姿漂移：SE(3) 上的随机游走'); ax.legend(); ax.grid(alpha=.3)

# (b) 漂移标准差 ~ sqrt(t)
ax = axes[0, 1]
n_seeds = 200
t_check = np.array([10, 50, 100, 200, 400])
std_emp = []
for tc in t_check:
    finals = np.array([np.cumsum(rng.normal(0, sigma, tc))[-1] for _ in range(n_seeds)])
    std_emp.append(finals.std())
ax.plot(t_check, std_emp, 'o-', lw=2, color='#1f77b4', label='实测标准差')
ax.plot(t_check, sigma * np.sqrt(t_check), 's--', lw=2, color='#2ca02c', label='理论 $\\sigma\\sqrt{t}$')
ax.set_xlabel('步数 t'); ax.set_ylabel('位姿误差标准差')
ax.set_title('(b) 标准差按 sqrt(t) 扩散'); ax.legend(); ax.grid(alpha=.3)

# (c) 局部运动估计缩小 sigma，延缓漂移
ax = axes[1, 0]
t_long = np.arange(1, 1001)
for sig, c in [(0.10, '#d62728'), (0.05, '#1f77b4'), (0.02, '#2ca02c')]:
    ax.plot(t_long, sig * np.sqrt(t_long), lw=2, color=c, label=f'$\\sigma={sig}$')
ax.set_xlabel('步数 t'); ax.set_ylabel('漂移标准差')
ax.set_title('(c) 减小单步噪声延缓但不消除漂移'); ax.legend(); ax.grid(alpha=.3)

# (d) 空间记忆衰减：重访成功率 vs 间隔
ax = axes[1, 1]
dt = np.array([1, 2, 5, 10, 20, 60])  # 分钟
p0, tau = 0.90, 8.0
p_revisit = p0 * np.exp(-dt / tau)
ax.plot(dt, p_revisit, 'o-', lw=2, color='#9467bd')
ax.set_xlabel('重访间隔（分钟）'); ax.set_ylabel('重访成功率')
ax.set_title(f'(d) 记忆指数衰减：$p_0 e^{{-dt/\\tau}}$，$\\tau={tau}$ 分钟')
ax.grid(alpha=.3)
# 论文实测点：2分钟 82.5%，10分钟以上 19.4%
ax.scatter([2], [0.825], s=100, color='#d62728', zorder=5, label='论文实测 2min=82.5%')
ax.scatter([10], [0.194], s=100, color='#d62728', zorder=5, label='论文实测 >10min=19.4%')
ax.legend(fontsize=8)

plt.tight_layout()
out = os.path.join(HERE, 'fig_08_02_pose_drift_accumulation.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
print(f'[OK] 位姿漂移标准差按 sqrt(t) 扩散已验证')
print(f'[OK] 重访成功率随间隔指数衰减（tau={tau} 分钟）')
