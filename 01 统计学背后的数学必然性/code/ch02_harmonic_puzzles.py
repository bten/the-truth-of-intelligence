# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：调和级数的两个反直觉问题
复现 archives/2587（运煤车最大路程）与 2520（与橡皮绳赛跑的蚂蚁）：
- 运煤车：最优策略的分段 ODE dN/ds = 1-2 ceil(N)，解给出 S=1+1/3+...+1/(2N-1) ~ 0.5 ln N；
- 蚂蚁与橡皮绳：蚂蚁的相对进度满足 x'(t)=v/(l+ut)，积分给出 x/l = (v/u) ln(1+ut/l)，终将到达终点。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# --- 运煤车：奇数倒数和 ---
def coal_distance(N):
    return sum(1/(2*k+1) for k in range(N))
for N in [1, 2, 5, 10, 100, 1000]:
    S = coal_distance(N)
    print('N=%4d  S=%.6f  0.5ln(2N-1)=%.6f' % (N, S, 0.5*np.log(2*N-1) if N > 1 else 0))
Ns = np.arange(1, 2001)
Ss = np.array([coal_distance(int(n)) for n in Ns])
# 逐段 ODE 数值积分验证：dN/ds = 1 - 2 ceil(N)
N0 = 20
Ncur = float(N0)
s = 0.0
ds = 1e-4
while Ncur > 0:
    step = min(ds, Ncur/(2*np.ceil(Ncur)-1))
    Ncur += (1-2*np.ceil(Ncur))*step
    s += step
print('逐段 ODE 积分 N=%d 得 S=%.6f，奇数倒数和=%.6f' % (N0, s, coal_distance(N0)))

# --- 蚂蚁与橡皮绳 ---
l, u, v = 100.0, 100.0, 0.01     # 米, 米/秒, 米/秒
T = np.linspace(0, 20, 400)
progress = (v/u)*np.log(1+u*T/l)   # 相对进度（应 <=1）
log10_t_end = np.log10(l/u) + (u/v)/np.log(10)
print('蚂蚁相对进度 t=20s: %.6f；理论到达时间 log10 = %.1f 秒' % (progress[-1], log10_t_end))
print('数值检查单调性 =', np.all(np.diff(progress) > 0))

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
ax[0].plot(Ns, Ss, color='#5470c6', label='奇数倒数和 S_N')
ax[0].plot(Ns, 0.5*np.log(2*Ns-1), '--', color='#c23531', label='0.5 ln(2N-1)')
ax[0].legend(fontsize=8); ax[0].set_title('运煤车距离 ~ 0.5 ln N')
ax[1].plot(np.arange(1, 31), [coal_distance(n) for n in range(1, 31)], 'o-', ms=3, color='#2f9e44')
ax[1].set_title('整数 N 的分段（奇数倒数和）')
ax[2].plot(T, progress, color='#c23531')
ax[2].axhline(1, ls='--', color='k')
ax[2].set_xlabel('t (s)'); ax[2].set_ylabel('相对进度 x/l')
ax[2].set_title('橡皮绳蚂蚁：对数也能走到头')
fig.suptitle('调和级数：慢到极致，却永不停止')
fig.tight_layout()
out = os.path.join(BASE_DIR, 'fig_01_02_harmonic_puzzles.png')
fig.savefig(out, dpi=140)
print('已生成', out)
