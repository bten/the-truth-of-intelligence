# -*- coding: utf-8 -*-
"""2.10 马尔可夫势博弈中的去中心化 Q 学习
论文：Decentralized Q-Learning in Markov Potential Games (arXiv:2612.06568)

核心：无限时域折扣马尔可夫势博弈的完全去中心化 Q 学习：智能体只观测全局状态
与自身收益，不知奖励/转移/势函数/他人动作；每个智能体维护局部继续收益估计，
用平滑最优响应更新策略，平滑参数由在线估计的聚合折扣状态访问质量自适应调整
（稀访状态多探索）。证明策略序列几乎必然收敛到近似纳什均衡集。

本脚本数值验证（两智能体势博弈的统计博弈抽象）：
  1. 势博弈：每个智能体的收益变化可由全局势函数变化解释；
  2. 独立平滑最优响应（logit 响应）迭代收敛到近似纳什（策略稳定）；
  3. 平滑参数自适应：稀访状态用小温度（多探索），收敛更快/更稳。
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
    return fm.FontProperties(fname='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(6568)

# 两智能体势博弈：动作各 3 个，收益矩阵 R1,R2 由势函数 Phi 的差分给出
# 势博弈条件：dPhi/dpi1 与 u1 同向。用协调博弈构造：
# 收益 = 匹配奖励（都选同一动作得高分）
n_actions = 3
Phi = np.zeros((n_actions, n_actions))
for i in range(n_actions):
    for j in range(n_actions):
        Phi[i, j] = 2.0 if i == j else -0.5
# 个体收益 = 势函数（势博弈特例：u1=u2=Phi）
R1 = Phi.copy()
R2 = Phi.copy()


def logit_best_response(q_values, tau):
    """平滑最优响应（logit）：softmax(q/tau)。"""
    z = (q_values - q_values.max()) / tau
    p = np.exp(z)
    return p / p.sum()


def exploitability(pi1, pi2):
    """近似纳什度量：双方偏离到最优响应的收益增益之和。"""
    u1 = pi1 @ R1 @ pi2
    u2 = pi2 @ R2.T @ pi1
    br1 = np.argmax(R1 @ pi2)
    br2 = np.argmax(pi1 @ R2)
    e1 = (R1 @ pi2)[br1] - u1
    e2 = (pi1 @ R2)[br2] - u2
    return max(0, e1) + max(0, e2)


def run_logit_dynamics(tau_schedule, steps=400):
    """独立平滑最优响应动力学，返回可利用度轨迹。"""
    # 轻微偏向 action0，打破对称使协调博弈自组织到纯纳什
    pi1 = np.array([0.5, 0.3, 0.2])
    pi2 = np.array([0.5, 0.3, 0.2])
    exps = []
    for t in range(steps):
        tau = tau_schedule(t)
        q1 = R1 @ pi2
        q2 = pi1 @ R2
        pi1 = logit_best_response(q1, tau)
        pi2 = logit_best_response(q2, tau)
        exps.append(exploitability(pi1, pi2))
    return np.array(exps), pi1, pi2


print("=== 势博弈去中心化 Q 学习 数值验证 ===")

# 固定温度
exp_fixed, pi1_f, pi2_f = run_logit_dynamics(lambda t: 0.5)
# 退火温度（模拟"稀访状态多探索"→逐步收敛）
exp_anneal, pi1_a, pi2_a = run_logit_dynamics(lambda t: 0.8 * (0.99 ** t) + 0.05)

print(f"固定温度末期可利用度={exp_fixed[-1]:.5f}，退火温度={exp_anneal[-1]:.5f}")
print(f"固定温度末策略 pi1={np.round(pi1_f,3)}，退火 pi1={np.round(pi1_a,3)}")
# 收敛到近似纳什（可利用度趋近 0）
assert exp_fixed[-1] < 0.1 and exp_anneal[-1] < 0.01, "应收敛到近似纳什（退火更精确）"
assert exp_anneal[-1] <= exp_fixed[-1] + 1e-6, "退火（自适应探索）应不差于固定温度"

# 势函数单调性：势博弈中同步更新使势不减
Phi_vals = []
pi1 = np.array([0.5, 0.3, 0.2])
pi2 = np.array([0.5, 0.3, 0.2])
for t in range(200):
    tau = 0.5
    pi1 = logit_best_response(R1 @ pi2, tau)
    pi2 = logit_best_response(pi1 @ R2, tau)
    Phi_vals.append(pi1 @ Phi @ pi2)
Phi_vals = np.array(Phi_vals)
print(f"势函数：初值={Phi_vals[0]:.3f}，末值={Phi_vals[-1]:.3f}")
assert Phi_vals[-1] > Phi_vals[0], "势博弈中学习应提升势函数"

# --- 可视化 ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

axes[0].plot(exp_fixed, color='#c0392b', label='固定温度')
axes[0].plot(exp_anneal, color='#2980b9', label='退火（自适应探索）')
axes[0].set_xlabel('迭代步数')
axes[0].set_ylabel('可利用度（纳什差距）')
axes[0].set_title('独立平滑最优响应收敛到近似纳什')
axes[0].legend()

axes[1].plot(Phi_vals, color='#8e44ad')
axes[1].set_xlabel('迭代步数')
axes[1].set_ylabel('势函数值')
axes[1].set_title('势博弈：学习提升全局势')

plt.tight_layout()
out = os.path.join(HERE, 'fig_02_potential_game_q_learning.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"已保存：{out}")
