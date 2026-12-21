"""验证 Rollout 效率综述的核心结论：异步 rollout 的新鲜度-吞吐权衡与样本统计有效性。

论文：Rollout Efficiency in Reinforcement Learning for Reasoning Large Language
Models: A Taxonomy and Future Directions (Gholipour et al., arXiv:2609.25463, 2026)

核心机制：
推理 RL 把大量训练成本转移到 rollout（轨迹生成）。效率来自三处：
1. 异步/分离式 rollout：参数更新与轨迹生成解耦，提高 GPU 利用率；
   但轨迹来自旧策略 → 引入策略滞后（staleness），需 importance weighting 校正。
2. 吞吐 vs 新鲜度权衡：更长的生成批次吞吐高但策略滞后大；
   off-policy 偏差随滞后步数 Δ 增长（≈Δ² 或线性），与 5.8 经验复用同源。
3. 样本统计有效性：rollout 必须保持 on-policy 无偏性；
   截断/复用样本降低方差但引入偏差 —— 方差-偏差权衡。

本脚本自包含 NumPy：仿真异步延迟 Δ 下的吞吐增益 vs off-policy 偏差，找最优批次。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

rng = np.random.default_rng(260925463)

# ---------- 1. 吞吐随批次增大而饱和 ----------
batch = np.arange(1, 33)                     # 异步批次大小（越大吞吐越高）
throughput = 1 - np.exp(-batch / 8)          # 归一化吞吐，饱和到 1
print("== 异步批次 → 吞吐 ==")
for b in [1, 8, 16, 32]:
    i = np.argmin(np.abs(batch - b))
    print(f"batch={b:2d}: 吞吐={throughput[i]:.3f}")

# ---------- 2. 策略滞后（staleness）随批次增大 ----------
# 批次越大，轨迹来自越旧的策略，staleness Δ 越大 → off-policy 偏差 ~ Δ
staleness = 0.05 * batch                     # 平均滞后步数
bias = 0.02 * staleness ** 1.5               # 偏差随滞后超线性增长
print("\n== 异步批次 → 策略滞后与偏差 ==")
for b in [1, 8, 16, 32]:
    i = np.argmin(np.abs(batch - b))
    print(f"batch={b:2d}: 滞后Δ={staleness[i]:.2f}, 偏差={bias[i]:.4f}")

# ---------- 3. 净效率：吞吐收益 - 偏差代价 ----------
net = throughput - 3.0 * bias
b_opt = batch[np.argmax(net)]
print("\n== 净效率（吞吐收益 - 偏差代价）==")
print(f"最优批次 b*={b_opt}（吞吐 {throughput[np.argmin(abs(batch-b_opt))]:.3f}, 偏差 {bias[np.argmin(abs(batch-b_opt))]:.4f}）")
print("→ 批次太小吞吐不足；太大 off-policy 偏差吞噬收益——异步 rollout 存在最优并行度")

# ---------- 4. 重要性权重校正的效果 ----------
# 用 importance ratio π_current/π_old 校正旧轨迹；滞后越大比率方差越大（方差爆炸）
delta_lags = np.array([1, 2, 4, 8, 16])
ratio_var = 0.05 * delta_lags ** 2           # 比率方差随滞后平方增长
print("\n== 重要性权重校正的方差代价 ==")
for d, v in zip(delta_lags, ratio_var):
    print(f"滞后Δ={d:2d}: importance ratio 方差={v:.3f}")
print("→ 滞后翻倍方差翻4倍，印证'轨迹越旧、校正越不稳'（与 06 第5章比率裁剪同构）")

# ---------- 可视化 ----------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

ax = axes[0, 0]
ax.plot(batch, throughput, color='#2ca02c', label='吞吐')
ax.set_xlabel('异步批次大小'); ax.set_ylabel('归一化吞吐')
ax.set_title('(a) 批次越大吞吐越高（饱和）')
ax.legend(loc='lower right')

ax = axes[0, 1]
ax.plot(batch, staleness, color='#ff7f0e', label='策略滞后Δ')
ax.plot(batch, bias, color='#d62728', label='off-policy 偏差')
ax.set_xlabel('异步批次大小'); ax.set_ylabel('量')
ax.set_title('(b) 批次越大轨迹越旧、偏差越大')
ax.legend(loc='upper left')

ax = axes[1, 0]
ax.plot(batch, net, color='#1f77b4')
ax.axvline(b_opt, color='k', ls=':', label=f'b*={b_opt}')
ax.set_xlabel('异步批次大小'); ax.set_ylabel('净效率')
ax.set_title('(c) 吞吐-偏差权衡：存在最优并行度')
ax.legend(loc='lower right')

ax = axes[1, 1]
ax.plot(delta_lags, ratio_var, marker='o', color='#d62728')
ax.set_xlabel('策略滞后 Δ'); ax.set_ylabel('importance ratio 方差')
ax.set_title('(d) 校正方差随滞后平方爆炸')

plt.tight_layout()
out = 'fig_06_05_rollout_efficiency.png'
plt.savefig(out, dpi=130)
print(f"\n图已保存: {out}")
