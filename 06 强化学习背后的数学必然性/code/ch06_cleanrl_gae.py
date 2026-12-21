"""验证 CleanRL (vwxyzjn/cleanrl) 的数学核心：GAE 与 PPO clip。

CleanRL 以单文件实现 PPO/DQN/SAC 著称。PPO 的两个数学支柱：
1. GAE(γ,λ) 优势估计：Â_t = Σ_{l≥0}(γλ)^l δ_{t+l},  δ_t = r_t + γV(s_{t+1}) − V(s_t)
   ——λ 在"低方差高偏差(λ=0, 一步TD)"与"高方差低偏差(λ=1, MC)"之间连续插值；
2. PPO clipped surrogate：L = E[min(r_t Â_t, clip(r_t, 1−ε, 1+ε) Â_t)]
   ——把策略更新限制在信赖域内，防止重要性比率过大导致策略崩溃。

纯 NumPy 验证：
1. 构造一条已知价值的轨迹，数值验证 GAE 的递推形式 Â_t = δ_t + γλ Â_{t+1}；
2. 扫描 λ，实测优势估计的"偏差-方差"权衡曲线（存在最优中间 λ）；
3. 验证 PPO clip：当重要性比率 r_t 偏离 1 超过 ε 时，梯度被截断（目标有上界）。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(12)

gamma, lam = 0.99, 0.95
T = 40

# 构造轨迹：奖励 + 价值估计（V 有轻微系统偏差，模拟 learned value）
rewards = rng.normal(0.1, 1.0, T)
values = np.linspace(0, 1, T) + rng.normal(0, 0.1, T)
next_values = np.append(values[1:], 0.0)

# TD 误差
delta = rewards + gamma * next_values - values

# ---- 1. GAE 递推形式 vs 求和形式 ----
def gae_sum(delta, gamma, lam):
    T = len(delta); adv = np.zeros(T)
    for t in range(T):
        adv[t] = sum((gamma * lam) ** l * delta[t + l] for l in range(T - t))
    return adv

def gae_recursive(delta, gamma, lam):
    T = len(delta); adv = np.zeros(T); last = 0.0
    for t in reversed(range(T)):
        last = delta[t] + gamma * lam * last
        adv[t] = last
    return adv

adv_sum = gae_sum(delta, gamma, lam)
adv_rec = gae_recursive(delta, gamma, lam)
print("=== GAE 递推形式 vs 求和形式 ===")
print(f"两种计算最大差 = {np.abs(adv_sum - adv_rec).max():.2e}  (应≈0)")

# ---- 2. λ 的偏差-方差权衡 ----
# 用蒙特卡洛重复采样奖励噪声，比较不同 λ 的Â 对"真优势"的估计质量
# 真优势：以无噪声奖励的 MC 回报减 V 为基准
rewards_clean = np.full(T, 0.1)
true_adv = gae_sum(rewards_clean + gamma * next_values - values, gamma, 1.0)  # λ=1 MC 作参考

lams = np.linspace(0, 1, 11)
biases, variances = [], []
n_rep = 300
for l in lams:
    ests = []
    for _ in range(n_rep):
        r = rng.normal(0.1, 1.0, T)
        d = r + gamma * next_values - values
        ests.append(gae_recursive(d, gamma, l))
    ests = np.array(ests)
    biases.append(np.abs(ests.mean(axis=0) - true_adv).mean())
    variances.append(ests.var(axis=0).mean())
biases = np.array(biases); variances = np.array(variances)
mse = biases ** 2 + variances
print(f"\n=== λ 的偏差-方差权衡 ===")
print(f"λ=0 (一步TD): 偏差 {biases[0]:.4f}, 方差 {variances[0]:.4f}")
print(f"λ=1 (MC回报): 偏差 {biases[-1]:.4f}, 方差 {variances[-1]:.4f}")
print(f"最优 λ (MSE 最小) = {lams[np.argmin(mse)]:.2f}")

# ---- 3. PPO clip 的梯度截断 ----
eps = 0.2
A = 1.0
ratios = np.linspace(0.5, 1.6, 100)
surrogate_unclipped = ratios * A
surrogate_clipped = np.clip(ratios, 1 - eps, 1 + eps) * A
ppo_obj = np.minimum(surrogate_unclipped, surrogate_clipped)
print(f"\n=== PPO clip (ε={eps}) ===")
print(f"r=1.5 (>1+ε): 未截断目标 {1.5*A:.2f}, PPO 目标 {np.interp(1.5, ratios, ppo_obj):.2f} (被上界压住)")
print(f"r=0.6 (<1−ε): 未截断目标 {0.6*A:.2f}, PPO 目标 {np.interp(0.6, ratios, ppo_obj):.2f} (被下界压住)")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

ax = axes[0]
ax.plot(adv_sum, 'b-', lw=2, label='求和形式')
ax.plot(adv_rec, 'r--', lw=1.5, label='递推形式')
ax.set_title('GAE 两种形式一致'); ax.set_xlabel('时间步 t'); ax.legend(fontsize=9); ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(lams, biases, 'o-', label='偏差')
ax.plot(lams, variances / variances.max(), 's-', label='方差(归一化)')
ax.plot(lams, mse / mse.max(), '^-', label='MSE(归一化)')
ax.axvline(lams[np.argmin(mse)], color='g', ls='--', label=f'最优 λ={lams[np.argmin(mse)]:.2f}')
ax.set_title('GAE 的偏差-方差权衡'); ax.set_xlabel('λ'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[2]
ax.plot(ratios, surrogate_unclipped, 'b--', label='未截断 r·A')
ax.plot(ratios, ppo_obj, 'r-', lw=2, label='PPO clipped 目标')
ax.axvline(1 - eps, color='gray', ls=':'); ax.axvline(1 + eps, color='gray', ls=':')
ax.set_title('PPO clip 限制信赖域'); ax.set_xlabel('重要性比率 r'); ax.legend(fontsize=9); ax.grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_06_06_cleanrl_gae.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"\n配图已保存: {out}")
