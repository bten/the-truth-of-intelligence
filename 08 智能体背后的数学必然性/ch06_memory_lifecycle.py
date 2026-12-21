"""验证 LLM 记忆机制综述的核心结构：记忆生命周期、参数内/外载体与KV记忆判别。

论文：Learning to remember: advances in memory mechanisms for large language models
(Han et al., Vicinagearth Vol.3 Art.15, Springer, 2026, DOI 10.1007/s44336-026-00044-1)

核心机制：
1. 完整生命周期：构建→维护→检索→巩固→遗忘→治理→评估。
   记忆库随时间增长，若不遗忘则噪声累积、检索信噪比下降（与本书 6.3 艾宾浩斯呼应）。
2. 参数外记忆（文本/图/数据库）：可编辑、可删除、可审计，但依赖检索质量；
   参数内记忆（权重/KV cache/激活）：与推理紧耦合、高效，但难编辑、难治理。
3. KV cache 判别准则：只有当 cache 被显式选择/持久化/检索/更新/遗忘时，
   才从"工作记忆"升级为"长期记忆机制"；单纯 PagedAttention 只是 serving 优化。
4. 记忆效用：随寿命增长，未经巩固的记忆因噪声稀释效用下降；
   经过巩固（合并为高层抽象）+ 遗忘（丢弃低价值）的库效用稳定。

本脚本自包含，用 NumPy 仿真记忆库的信噪比演化、检索精度与治理开销。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

rng = np.random.default_rng(4436)

# ---------- 1. 生命周期：记忆累积 vs 遗忘 ----------
T = 200                                  # 时间步（会话轮数）
true_val = rng.beta(2, 5, T)              # 每条记忆的真实价值（多数低价值）
retrieved = np.zeros(T)

# 策略 A：全量保留（无遗忘）
kept_all = np.arange(T)
# 策略 B：巩固+遗忘——只保留价值>阈值的，并合并相似项
threshold = 0.35
kept_curated = true_val > threshold

print("== 记忆库的平均价值（信号质量）演化 ==")
for t in [20, 60, 120, 200]:
    mean_all = true_val[:t].mean()
    vals = true_val[:t][true_val[:t] > threshold]
    mean_cur = vals.mean() if len(vals) else 0
    print(f"t={t:3d}: 全量库规模={t:3d} 均价值={mean_all:.3f}, "
          f"策展库规模={int(kept_curated[:t].sum()):3d} 均价值={mean_cur:.3f}")
print("→ 全量保留：库线性膨胀、均价值被大量低价值项稀释；策展：库小但均价值高")

# ---------- 2. 检索精度：相关记忆固定、低价值干扰项堆积 → 带噪检索退化 ----------
# 设高价值(相关)记忆固定 5 条，低价值干扰项从 5 堆到 400；
# 检索器只看到 scores = 价值 + 噪声(σ=0.5)，噪声越大越难把相关项排进 top-k。
k = 5
n_rel = 5
noise_sigma = 0.5
noise_counts = np.array([5, 20, 50, 100, 200, 400])
precision = []
for n_low in noise_counts:
    rel = rng.uniform(0.7, 0.9, n_rel)         # 相关记忆
    low = rng.uniform(0, 0.2, n_low)           # 低价值干扰
    vals = np.concatenate([rel, low])
    scores = vals + rng.normal(0, noise_sigma, len(vals))
    top_idx = np.argsort(scores)[-k:]
    precision.append((vals[top_idx] > 0.5).sum() / k)
precision = np.array(precision)
print("\n== 带噪检索精度 vs 干扰项堆积（相关记忆固定）==")
for nc, p in zip(noise_counts, precision):
    print(f"干扰项={nc:3d}: top-{k} 精度={p:.2f}")
print(f"→ 干扰项 5→400 时精度 {precision[0]:.2f}→{precision[-1]:.2f}：无遗忘的库越大越难检索（与 6.7 呼应）")

# ---------- 3. KV cache 判别准则 ----------
# 工作记忆 vs 长期记忆：是否被显式持久化/检索/更新/遗忘
# 用"跨会话复用率"衡量是否升级为长期记忆
mechanisms = [
    ('PagedAttention', 0.0,  '分页调度，无显式选择/持久化 → 仅 serving 优化'),
    ('StreamingLLM',   0.1,  '保留注意力汇点，弱选择 → 边界工作记忆'),
    ('SnapKV',         0.6,  '显式压缩选择 KV → 具备记忆机制雏形'),
    ('LongMem',        0.9,  '辅助网络检索历史 KV 并持久化 → 真长期记忆'),
]
print("\n== KV cache 记忆判别（跨会话复用率）==")
for name, reuse, desc in mechanisms:
    print(f"{name:15s} 复用率={reuse:.1f}  {desc}")

# ---------- 4. 参数内 vs 参数外记忆的可编辑性-效率权衡 ----------
# 可编辑性（能定向修改）vs 推理耦合度（效率）
substrates = ['文本记忆', '图记忆', '数据库记忆', 'KV/激活', '权重/适配器']
editability = np.array([0.95, 0.85, 0.90, 0.30, 0.15])   # 可编辑、可删除、可审计
efficiency = np.array([0.35, 0.40, 0.45, 0.85, 0.95])    # 与推理耦合、检索延迟低
print("\n== 记忆载体：可编辑性 vs 推理效率 ==")
for s, e, f in zip(substrates, editability, efficiency):
    print(f"{s:10s} 可编辑性={e:.2f}, 推理效率={f:.2f}")
print("→ 参数外易治理但慢，参数内快但难改——二者互补而非替代")

# ---------- 可视化 ----------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

ax = axes[0, 0]
ticks = np.arange(20, 201, 20)
mean_all_curve = [true_val[:t].mean() for t in ticks]
mean_cur_curve = [true_val[:t][true_val[:t] > threshold].mean()
                  if (true_val[:t] > threshold).any() else 0 for t in ticks]
ax.plot(ticks, mean_all_curve, label='全量保留(无遗忘)', color='#d62728')
ax.plot(ticks, mean_cur_curve, label='巩固+遗忘(策展)', color='#2ca02c')
ax.set_xlabel('会话轮数 / 库规模')
ax.set_ylabel('库平均价值（信号质量）')
ax.set_title('(a) 生命周期：策展维持信号质量')
ax.legend(loc='lower right')

ax = axes[0, 1]
ax.plot(noise_counts, precision, marker='o', ms=5, color='#1f77b4')
ax.set_xlabel('低价值干扰项数量（相关记忆固定5条）')
ax.set_ylabel(f'top-{k} 检索精度')
ax.set_title('(b) 干扰堆积使带噪检索退化')
ax.set_ylim(0, 1.05)

ax = axes[1, 0]
names = [m[0] for m in mechanisms]; reuse = [m[1] for m in mechanisms]
colors = ['#cccccc', '#ff7f0e', '#1f77b4', '#2ca02c']
ax.bar(names, reuse, color=colors)
ax.axhline(0.5, color='r', ls=':', label='长期记忆门槛')
ax.set_ylabel('跨会话复用率')
ax.set_title('(c) KV 记忆判别准则')
ax.tick_params(axis='x', rotation=15)
ax.legend(loc='upper left')

ax = axes[1, 1]
x = np.arange(len(substrates)); w = 0.38
ax.bar(x - w/2, editability, w, label='可编辑/可治理', color='#2ca02c')
ax.bar(x + w/2, efficiency, w, label='推理效率', color='#1f77b4')
ax.set_xticks(x); ax.set_xticklabels(substrates, rotation=15)
ax.set_ylabel('得分')
ax.set_title('(d) 参数内/外载体的互补权衡')
ax.legend(loc='lower left')

plt.tight_layout()
out = 'fig_08_06_memory_lifecycle.png'
plt.savefig(out, dpi=130)
print(f"\n图已保存: {out}")
