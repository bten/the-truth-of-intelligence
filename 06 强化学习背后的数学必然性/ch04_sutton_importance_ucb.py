"""验证 Sutton & Barto《Reinforcement Learning: An Introduction》Python 复现的数学核。

ShangtongZhang/reinforcement-learning-an-introduction 逐章复现教材图表，全部文件
自包含（numpy + matplotlib）。本脚本聚焦三个基础定理：

1. 多臂老虎机的 UCB 置信上界：a_t = argmax_a [Q_t(a) + c√(ln t / N_t(a))]
   ——"乐观面对不确定性"的解析形式，实测次线性遗憾；
2. 重要性采样：用行为策略 b 的样本估计目标策略 π 的价值
   V(π) = E_{τ~b}[ ρ_τ · G_τ ],  ρ_τ = ∏ π(a|s)/b(a|s)
   ——采样分布修正的必然（似然比加权）；
3. TD(0) 自举：V(s) ← V(s) + α[r + γV(s') − V(s)]
   ——用后继估计替代完整回报，牺牲小偏差换方差骤降。

纯 NumPy 验证，无需 gym。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(1)

# ========== 1. UCB 多臂老虎机 ==========
def run_bandit(policy, n_arms=10, T=2000, seeds=200):
    q_true = rng.normal(0, 1, n_arms)
    regrets = np.zeros(T)
    for _ in range(seeds):
        Q = np.zeros(n_arms); N = np.zeros(n_arms)
        for t in range(T):
            a = policy(Q, N, t)
            r = q_true[a] + rng.normal()
            N[a] += 1
            Q[a] += (r - Q[a]) / N[a]
            regrets[t] += q_true.max() - q_true[a]
    return regrets / seeds

def eps_greedy(Q, N, t, eps=0.1):
    return rng.integers(len(Q)) if rng.random() < eps else np.argmax(Q + 1e-9 * rng.random(len(Q)))

def ucb(Q, N, t, c=2.0):
    if (N == 0).any():
        return np.argmin(N)
    return np.argmax(Q + c * np.sqrt(np.log(t + 1) / N))

reg_eps = run_bandit(eps_greedy)
reg_ucb = run_bandit(ucb)
print("=== UCB 多臂老虎机（单步遗憾，200 seeds 平均）===")
print(f"ε-greedy: 初始单步遗憾 {reg_eps[:50].mean():.3f} → 末 100 步 {reg_eps[-100:].mean():.3f}")
print(f"UCB     : 初始单步遗憾 {reg_ucb[:50].mean():.3f} → 末 100 步 {reg_ucb[-100:].mean():.3f}")
print(f"UCB 遗憾增速是否次线性? 末100步单步遗憾 {reg_ucb[-100:].mean():.3f} << 初始 {reg_ucb[:100].mean():.3f}")

# ========== 2. 重要性采样 ==========
# 状态 s，行为策略 b 与目标策略 π 的动作分布（离散 5 动作）
b = np.array([0.5, 0.2, 0.15, 0.1, 0.05])
pi = np.array([0.05, 0.1, 0.15, 0.2, 0.5])
rewards = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
V_true = pi @ rewards                  # 目标策略真值
n = 20000
acts = rng.choice(5, size=n, p=b)      # 从行为策略采样
rs = rewards[acts]
rho = pi[acts] / b[acts]               # 似然比
V_is = (rho * rs).mean()
V_naive = rs.mean()                    # 不修正 → 估计的是 b 的价值
print(f"\n=== 重要性采样 ===")
print(f"目标策略真值 V(π) = {V_true:.4f}")
print(f"IS 修正估计       = {V_is:.4f}  (误差 {abs(V_is-V_true):.4f})")
print(f"不修正（行为策略） = {V_naive:.4f}  (估计的是 V(b)={b@rewards:.4f})")

# 加权重要性采样（方差更低）
rho_sum = rho.sum()
V_wis = (rho * rs).sum() / rho_sum if rho_sum > 0 else 0
print(f"加权 IS 估计       = {V_wis:.4f}")

# ========== 3. TD(0) 自举 vs MC ==========
# 经典 19 状态随机游走：状态 1..19，两端 0/20 为终止；右端奖励 +1，左端 0
# 每步以 0.5 概率左右移动。真值 V(s)=s/20（线性）。
gamma = 1.0
n_states = 21

def true_v(s):
    return s / 20.0

def rollout(start=None):
    """一次完整轨迹（默认随机起点，覆盖所有状态）"""
    s = start if start is not None else int(rng.integers(1, 20)); traj = []
    while 0 < s < 20:
        s2 = s + (1 if rng.random() < 0.5 else -1)
        r = 1.0 if s2 == 20 else 0.0
        traj.append((s, r, s2))
        s = s2
    return traj

# MC vs TD 多次独立轨迹的估计方差（批次更新，观察收敛后的方差）
n_traj = 300
alpha = 0.05
mc_est = np.zeros((n_traj, 19)); td_est = np.zeros((n_traj, 19))
for k in range(n_traj):
    vmc = np.zeros(n_states); vtd = np.zeros(n_states)
    for _ in range(400):
        tr = rollout(int(rng.integers(1, 20)))
        G = 0.0
        for s, r, s2 in reversed(tr):   # MC：完整回报
            G = r + gamma * G
            vmc[s] += alpha * (G - vmc[s])
        for s, r, s2 in tr:             # TD(0)：后继自举
            vtd[s] += alpha * (r + gamma * vtd[s2] - vtd[s])
    mc_est[k] = vmc[1:20]; td_est[k] = vtd[1:20]

mc_bias = np.abs(mc_est.mean(axis=0) - np.array([true_v(s) for s in range(1, 20)])).mean()
td_bias = np.abs(td_est.mean(axis=0) - np.array([true_v(s) for s in range(1, 20)])).mean()
mc_var = mc_est.var(axis=0).mean(); td_var = td_est.var(axis=0).mean()
print(f"\n=== TD(0) 自举 vs MC（19 状态随机游走）===")
print(f"真值 V(s)=s/20；MC 平均偏差 {mc_bias:.4f}, TD 平均偏差 {td_bias:.4f}")
print(f"估计方差: MC {mc_var:.6f} vs TD {td_var:.6f}  (TD 应显著更低)")
print(f"TD 以略高偏差换 {mc_var/(td_var+1e-12):.0f}× 方差下降")

# ========== 可视化 ==========
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

ax = axes[0]
ax.plot(reg_eps, label='ε-greedy', lw=1.5)
ax.plot(reg_ucb, label='UCB', lw=1.5)
ax.set_title('UCB 单步遗憾递减（次线性遗憾）'); ax.set_xlabel('步数'); ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = axes[1]
ax.bar(['V(b) 不修正', 'IS 修正', '真值 V(π)'], [V_naive, V_is, V_true], color=['gray', 'tab:green', 'tab:blue'])
ax.set_title('重要性采样修正分布偏差'); ax.grid(alpha=0.3, axis='y')

ax = axes[2]
ax.bar(['MC 方差', 'TD 方差'], [mc_var, td_var], color=['tab:blue', 'tab:red'])
ax.set_title('TD 自举以小偏差换低方差'); ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_06_04_sutton_importance_ucb.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"\n配图已保存: {out}")
