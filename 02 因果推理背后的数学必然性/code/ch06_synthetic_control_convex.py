"""验证 CausalPy 合成控制法的凸单纯形对偶——用控制单元的凸组合重建反事实。

依据 pymc-labs/CausalPy 的 SyntheticControl：从处理前数据学习控制权重 w，
满足 w>=0 且 Σw=1（凸单纯形约束），使 w 加权的控制轨迹拟合处理单元轨迹；
把该权重外推到处理后即得到"若未处理"的反事实，差值即因果效应。
这就是本书第 5 章"合成控制凸单纯形对偶克隆虚拟反事实替身"的数值版。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(11)
T_pre, T_post = 40, 25
T = T_pre + T_post
t = np.arange(T)
# 5 个控制（donor）单元，共享一个潜在因子 + 各自噪声
common = np.cumsum(np.random.randn(T)) * 0.5
donors = np.column_stack([common + np.random.randn(T) * 0.4 + i * 0.3 for i in range(5)])
# 处理单元在预处理期是某几个 donor 的凸组合 + 小噪声
w_true = np.array([0.45, 0.30, 0.15, 0.10, 0.0])
treated_pre = donors[:T_pre] @ w_true + np.random.randn(T_pre) * 0.05
# 处理后施加真实处理效应 +3.0
effect = 3.0
treated_post = donors[T_pre:] @ w_true + effect + np.random.randn(T_post) * 0.05
treated = np.concatenate([treated_pre, treated_post])

# 在预处理期学习凸权重：min ||X_pre w - y_pre||^2, s.t. w>=0, Σw=1
# 用「投影梯度下降」在概率单纯形上优化（纯 NumPy，无外部依赖）
def project_simplex(v):
    """欧氏投影到 {w>=0, Σw=1}：排序求阈值 theta。"""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    rho = np.nonzero(u - cssv / np.arange(1, len(v) + 1) > 0)[0][-1]
    theta = cssv[rho] / (rho + 1)
    return np.maximum(v - theta, 0.0)

Xp = donors[:T_pre]
w = np.ones(5) / 5
lr = 0.05
for _ in range(20000):
    grad = 2 * Xp.T @ (Xp @ w - treated_pre)
    w = project_simplex(w - lr * grad / T_pre)
w_hat = w
fit_loss = np.sum((Xp @ w_hat - treated_pre) ** 2)
print(f"真实权重: {np.round(w_true, 3)}")
print(f"学到权重: {np.round(w_hat, 3)}")
print(f"权重和 = {w_hat.sum():.4f} (应=1), 非负 = {np.all(w_hat >= -1e-9)}")
print(f"预处理拟合 R² = {1 - fit_loss / np.var(treated_pre):.4f}")

# 反事实 = 权重外推到处理后
counterfactual_post = donors[T_pre:] @ w_hat
impact = treated_post - counterfactual_post
print(f"估计处理效应 = {impact.mean():.4f} (真值 {effect})")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(t[:T_pre], treated_pre, 'k-', lw=2, label='处理单元（预处理）')
axes[0].plot(t[:T_pre], donors[:T_pre] @ w_hat, 'r--', lw=2, label='合成控制（拟合）')
axes[0].axvline(T_pre - 0.5, color='gray', ls=':')
axes[0].set_title('预处理期：凸组合重建处理单元'); axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(t[T_pre:], treated_post, 'k-', lw=2.5, label='实际处理单元')
axes[1].plot(t[T_pre:], counterfactual_post, 'b--', lw=2.5, label='合成反事实（若未处理）')
axes[1].fill_between(t[T_pre:], counterfactual_post, treated_post, color='red', alpha=0.2,
                     label=f'因果效应 ≈ {impact.mean():.2f}')
axes[1].axhline(effect, color='g', ls=':', label=f'真实效应 {effect}')
axes[1].set_title('处理后：实际 vs 反事实 = 因果净效应'); axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_02_06_synthetic_control_convex.png', dpi=150)
plt.show()
