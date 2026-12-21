"""验证 minimind 的 PO 算法统一框架与 GRPO 组内相对优势。

依据 jingyaogong/minimind README 的「PO 算法统一视角」：
所有策略优化算法都在最大化 J = E[Φ(r_t,A_t) - h(KL_t)]，
差别只在策略项 Φ、优势项 A、正则项 h 的设计。
GRPO 的核心创新是用组内归一化 A_{i,j}=(R_{i,j}-μ_i)/(σ_i+ε) 取代 Critic，
省掉价值网络。本脚本验证：(1) 组内归一化使优势均值为0、方差为1；
(2) 退化组（奖励全相同）时优势归零、学习信号消失；
(3) 各 PO 算法的裁剪/归一化行为差异。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(4)
eps = 1e-4


def group_advantage(R):
    """GRPO 组内相对优势：(R-μ)/(σ+ε)。R 形状 (n_groups, n_samples)。"""
    mu = R.mean(axis=1, keepdims=True)
    sigma = R.std(axis=1, keepdims=True)
    return (R - mu) / (sigma + eps)


# (1) 正常组：组内归一化
R = np.array([
    [1.0, 3.0, 2.0, 4.0, 0.0],   # 一组 5 个采样
    [5.0, 5.0, 6.0, 4.0, 5.0],
    [2.0, 1.0, 3.0, 3.0, 1.0],
])
A = group_advantage(R)
print("各组优势均值:", np.round(A.mean(axis=1), 6), "(应≈0)")
print("各组优势方差:", np.round(A.std(axis=1), 6), "(应≈1)")

# (2) 退化组：奖励全相同
R_deg = np.array([[2.0, 2.0, 2.0, 2.0, 2.0]])
A_deg = group_advantage(R_deg)
print(f"退化组优势: {np.round(A_deg, 6)} (全0 → 无学习信号)")

# (3) 各 PO 算法对概率比 r 的目标行为
r = np.linspace(0.5, 2.0, 400)
Apos = 1.0
clip_eps = 0.2
# PPO: min(r*A, clip(r)*A)
ppo = np.minimum(r * Apos, np.clip(r, 1 - clip_eps, 1 + clip_eps) * Apos)
# GRPO: 同 PPO 但优势来自组内归一化（这里展示裁剪形状）
grpo = ppo.copy()
# CISPO: clip(r,0,high)*log r * A —— ratio 只作权重，梯度不被截断
cispo = np.minimum(r, 1 + clip_eps) * np.log(r) * Apos
# DPO 的隐式（用 log ratio 的 logistic，示意形状）
dpo = np.log(1 / (1 + np.exp(-2 * np.log(r))))

print(f"r=2.0 时 PPO 目标={ppo[-1]:.3f} (被clip封顶), CISPO 目标仍在增长={cispo[-1]:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左：组内归一化前后
x = np.arange(15)
axes[0].plot(x, R.flatten(), 'o-', color='#95a5a6', label='原始奖励 R')
axes[0].plot(x, A.flatten(), 's-', color='#e74c3c', label='GRPO 组内优势 A')
for g in range(3):
    axes[0].axvline(g * 5 + 4.5, color='k', ls=':', alpha=0.5)
axes[0].axhline(0, color='k', lw=1)
axes[0].set_title('GRPO 组内归一化：每组优势均值归零')
axes[0].set_xlabel('样本（按组切分）'); axes[0].set_ylabel('数值'); axes[0].legend(); axes[0].grid(alpha=0.3)

# 右：PO 算法的策略目标形状
axes[1].plot(r, ppo, 'b-', lw=2.5, label='PPO / GRPO 裁剪目标')
axes[1].plot(r, cispo, 'g-', lw=2.5, label='CISPO（ratio 作权重，梯度不断）')
axes[1].axvline(1 + clip_eps, color='r', ls='--', label=f'clip 上界 1+ε={1+clip_eps}')
axes[1].set_title('PO 统一框架下不同策略项的差异')
axes[1].set_xlabel('概率比 r_t'); axes[1].set_ylabel('策略目标 Φ(r,A)'); axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_07_08_grpo_group_advantage.png', dpi=150)
plt.show()
