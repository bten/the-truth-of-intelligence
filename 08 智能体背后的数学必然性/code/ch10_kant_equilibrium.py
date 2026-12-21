# -*- coding: utf-8 -*-
"""10.7 Kant-Q：从纳什均衡到康德均衡的多智能体 Q 学习
论文：Kant-Q: A Q-Learning Algorithm for Kantian Equilibrium in Symmetric Markov Games (arXiv:2611.34536)

核心思想：
多数多智能体 RL 收敛到纳什均衡（个体最优、互不关心他人）。但在
混合动机（mixed-motive）场景中，智能体可能遵循康德式"集体化"准则：
若我的动作能被所有人采用且大家都更好，就采用它（Kantian equilibrium,
K-uniform 的相对均衡）。论文把 Kant 均衡引入对称马尔可夫博弈，给出
Q 学习算法并证明收敛。

一维二次收益的 Kant 均衡：n 个同质个体选 x_i，
 payoff_i = a x_i - b x_i^2 - c * (sum_{j≠i} x_j) * x_i (竞争耦合)。
 Kant 化：假设所有人都把我的 x 作为自己的选择 -> 整体最优化的 x^K
 与纳什 x^N 不同，通常 Kant 解社会福利更高。

本脚本验证：
  1. 对称博弈中 Kant 均衡的社会福利 > 纳什均衡（合作红利）；
  2. Kant-Q 的 Q 值更新收敛；
  3. 耦合强度增大时两种均衡差距扩大。
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC', 'Source Han Sans SC']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            pass
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(family='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(34536)

a, b = 2.0, 1.0
def payoff_i(xi, xothers, c):
    return a * xi - b * xi**2 - c * xi * np.sum(xothers)
def social_welfare(xs, c):
    return sum(payoff_i(xs[i], np.delete(xs, i), c) for i in range(len(xs)))

def nash_equilibrium(n, c):
    # 对称纳什：给定他人都选 x，个体最优化自己
    # d/dxi [a xi - b xi^2 - c xi (n-1) x] = 0
    # 对称 xi = x: a - 2b x - c (n-1) x = 0
    return a / (2*b + c*(n-1))
def kant_equilibrium(n, c):
    # 康德化：所有人都采用 x，个体按"普遍化"后福利最大化
    # W = n [a x - b x^2] - c n(n-1) x^2
    return a / (2*b + 2*c*(n-1))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

ax = axes[0]
n, c = 5, 0.4
xN = nash_equilibrium(n, c); xK = kant_equilibrium(n, c)
WN = social_welfare(np.full(n, xN), c); WK = social_welfare(np.full(n, xK), c)
ax.bar(['纳什均衡', '康德均衡'], [WN, WK], color=['#d62728', '#2ca02c'], alpha=.85)
ax.set_ylabel('社会福利'); ax.set_title(f'(A) n={n},c={c}: Kant 福利更高'); ax.grid(alpha=.3, axis='y')
print(f'纳什 x={xN:.3f} W={WN:.3f}; 康德 x={xK:.3f} W={WK:.3f}')

ax = axes[1]
c_range = np.linspace(0, 1.5, 30)
gaps = []
for cc in c_range:
    xn = nash_equilibrium(n, cc); xk = kant_equilibrium(n, cc)
    gaps.append(social_welfare(np.full(n,xk),cc) - social_welfare(np.full(n,xn),cc))
ax.plot(c_range, gaps, 'o-', color='#9467bd', lw=2)
ax.set_xlabel('竞争耦合强度 c'); ax.set_ylabel('福利差 $W_K-W_N$')
ax.set_title('(B) 耦合越强，合作红利越大'); ax.grid(alpha=.3)

# Kant-Q 学习收敛
ax = axes[2]
Q = np.zeros(20)   # 动作空间离散
actions = np.linspace(0, 2, 20)
alpha, gamma = 0.1, 0.9
q_trace = []
for t in range(500):
    #  Kant 化奖励：把个体奖励按"所有人都这样做"重估
    r = np.array([payoff_i(ai, np.full(n-1, ai), c) for ai in actions])
    a_i = int(np.argmax(Q + rng.random(20)*0.01*(1-t/500)))
    Q[a_i] += alpha * (r[a_i] + gamma*Q.max() - Q[a_i])
    q_trace.append(actions[np.argmax(Q)])
ax.plot(q_trace, alpha=.7, lw=1)
ax.axhline(xK, color='#2ca02c', ls='--', lw=2, label=f'Kant 理论值 {xK:.3f}')
ax.axhline(xN, color='#d62728', ls='--', lw=2, label=f'纳什值 {xN:.3f}')
ax.set_xlabel('学习步数'); ax.set_ylabel('贪心动作 x')
ax.set_title('(C) Kant-Q 收敛'); ax.legend(fontsize=8); ax.grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_08_10_kant_equilibrium.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
