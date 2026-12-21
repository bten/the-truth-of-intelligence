# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：从随机游走到路径积分——布朗运动的路径概率泛函
复现科学空间《路径积分系列》(archives/3750, 3757, 3762) 的核心链条：
母函数 -> 傅里叶极限 -> 扩散方程 Green 函数 -> 路径积分作用量 -> 最可几路径。
"""
import os
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
np.random.seed(3757)
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 1. 对称随机游走：母函数 ((z+z^-1)/2)^n 的二项系数 -> 高斯
n = 30
k = np.arange(n+1)
pk = np.array([math.comb(n, int(i)) / 2**n for i in k])
pos = 2*k - n
mean = (pos*pk).sum(); var = ((pos-mean)**2*pk).sum()
print("=" * 60)
print("二项随机游走 n=%d：均值=%.4f 方差=%.4f（理论 n=%d）" % (n, mean, var, n))

# 2. 取 Delta x^2 = alpha Delta t 极限 -> 高斯 Green 函数
alpha = 1.0
T = 1.0
t = np.linspace(-6, 6, 400)
P = 1/np.sqrt(2*np.pi*alpha*T)*np.exp(-t**2/(2*alpha*T))
print("Green 函数归一化积分 = %.6f（理论 1）" % np.trapezoid(P, t))

# 3. 蒙特卡洛：随机游走经验分布 vs 高斯 Green 函数
N = 20000; steps = 400
ds = np.sqrt(alpha*T/steps)
S = np.zeros(N)
for _ in range(steps):
    S += np.random.choice([-ds, ds], size=N)
hist, edges = np.histogram(S, bins=60, range=(-6, 6), density=True)
ctr = (edges[:-1]+edges[1:])/2
grid = 1/np.sqrt(2*np.pi*alpha*T)*np.exp(-ctr**2/(2*alpha*T))
print("MC 经验分布 vs Green 函数 最大绝对偏差 = %.4f" % np.abs(hist-grid).max())

# 4. 路径积分作用量：S[x]=∫(1/2 xdot^2 - V)dx；数值验证最可几路径满足 Newton 方程
# 简谐振子 V=x^2/2，边界 x(0)=0, x(1)=1。离散化作用量，梯度下降求极小路径
M = 60                                   # 区间 [0,1] 分成 M 段，共 M+1 个格点
x = np.linspace(0, 1, M+1)[1:-1]         # 内部自由变量：M-1 个
dx = 1.0/M
x0, x1 = 0.0, 1.0

def action_and_grad(xv):
    path = np.concatenate(([x0], xv, [x1]))
    v = (path[1:]-path[:-1])/dx
    S = 0.5*np.sum(v**2)*dx + 0.5*np.sum(path[1:-1]**2)*dx
    # 对内部点 path[j] (j=1..M-1) 求导：d/dx_j [0.5*Σv^2*dx] = v_{j-1} - v_j
    g = (v[:-1] - v[1:]) + path[1:-1]*dx
    return S, g

eta = 0.004
for _ in range(5000):
    _, g = action_and_grad(x)
    if not np.all(np.isfinite(x)):
        break
    x -= eta*g

# 解析最可几路径（经典解）：x(t)=sinh(t)/sinh(1)
# 内部点 x[0] 对应 t=dx, ..., 最后内部点对应 t=1-dx
tt = np.linspace(0, 1, M+1)
xcl = np.sinh(tt)/np.sinh(1.0)
num_path = np.concatenate(([x0], x, [x1]))
err = np.abs(num_path-xcl).max()
print("最可几路径：数值解 vs 解析解 x(t)=sinh(t)/sinh(1) 最大误差 = %.2e" % err)
print("=" * 60)

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].bar(pos, pk, width=0.8); axes[0].set_title('母函数二项分布'); axes[0].set_xlabel('位置')
axes[1].plot(t, P, 'b-', lw=2, label='Green 函数'); axes[1].bar(ctr, hist, width=0.12, alpha=.5, label='MC'); axes[1].legend(); axes[1].set_title('随机游走极限→扩散')
axes[2].plot(tt, xcl, 'b-', lw=2, label='解析'); axes[2].plot(tt, num_path, 'r--', label='作用量极小'); axes[2].legend(); axes[2].set_title('最可几路径 δS=0')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_06_path_integral.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
