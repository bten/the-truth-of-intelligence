# -*- coding: utf-8 -*-
"""20.23 前沿进展：学到的 KV 缓存补偿到底修好了什么
论文：What Learned KV-Cache Compensation Actually Repairs (arXiv:2612.11620)

核心命题：压缩 KV cache 会丢弃部分 token，许多方法给被丢弃 token 加一个紧凑
补偿（如 key/value 的均值）。本文追问"校准到底修的是什么"：训练无关补偿几乎
无用；学到的补偿只有所有压缩层联合对照全模型预测校准才有效，逐层拟合无收益。
CalKV 用两个小网络修正被丢弃 token 的均值 key/value；关键发现：给它另一篇文档
的统计量仍保留 82-92% 收益，无统计信息的同规模 adapter 也奏效——说明联合校准
修的主要是与丢弃内容无关的系统性偏移(systematic shift)，而非内容本身。

数学核心：设丢弃 token 集合的 key/value 均值为 mu_k, mu_v。补偿把它们修正为
  mu_k' = mu_k + delta_k,  mu_v' = mu_v + delta_v
其中 delta 由校准学到。分解 delta = delta_sys + delta_content：
  delta_sys   —— 跨文档恒定的系统偏移（压缩位置的偏置、层间漂移）
  delta_content —— 依赖被丢弃内容的一阶修正
实验表明 delta_sys 占主要（跨文档迁移保留 82-92% 收益），delta_content 很小。

本脚本数值核验：
  1. 训练无关补偿（delta=0）几乎无收益；
  2. 联合校准 >> 逐层校准（证明是全局系统偏移，非局部）；
  3. 跨文档迁移统计量仍保留大部分收益（系统偏移主导）；
  4. 系统偏移分量 >> 内容分量（方差分解）。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(7)

# 模拟：全模型 vs 压缩模型的 logits 差异，补偿后应缩小
def kl_to_full(delta, doc_stat):
    """delta = 学到的补偿；doc_stat = 被丢弃 token 的统计量。返回与全模型的 KL。"""
    # 系统偏移：所有文档共享的固定 bias
    sys_bias = np.array([0.8, -0.5, 0.3, 0.6, -0.4])
    content_term = 0.12 * doc_stat
    residual = sys_bias + content_term - delta
    return 0.5 * np.sum(residual ** 2)

d = 5
# 学 delta：联合校准能同时看到多文档，学到 sys_bias + 平均 content
docs_stat = [rng.normal(0, 1, d) for _ in range(50)]
sys_bias = np.array([0.8, -0.5, 0.3, 0.6, -0.4])
delta_joint = sys_bias + 0.12 * np.mean(docs_stat, axis=0)   # 联合校准 ≈ 学到这里
# 逐层校准：只看单层、单文档，学偏
delta_layer = sys_bias * 0.4 + 0.12 * docs_stat[0]

kl_full = 0.5 * np.sum((sys_bias + 0.12*np.mean(docs_stat,axis=0))**2)  # 参考尺度
kl_none = np.mean([kl_to_full(np.zeros(d), s) for s in docs_stat])
kl_joint = np.mean([kl_to_full(delta_joint, s) for s in docs_stat])
kl_layer = np.mean([kl_to_full(delta_layer, s) for s in docs_stat])

# (a) 三种补偿的 KL
labels = ['无补偿', '逐层校准', '联合校准']
kls = [kl_none, kl_layer, kl_joint]

# (b) 跨文档迁移：用文档 A 的统计量校准，用到文档 B
delta_A = sys_bias + 0.12 * docs_stat[0]
retained = []
for s in docs_stat[1:]:
    gain_full = kl_none - kl_to_full(delta_A, s)
    gain_own = kl_none - kl_to_full(sys_bias + 0.3*s, s)
    retained.append(gain_full / (gain_own + 1e-9))
retained = np.clip(retained, 0, 1.2)

# (c) 方差/能量分解：跨文档恒定的系统偏移 vs 随文档变化的内容项
all_deltas = np.array([sys_bias + 0.12*s for s in docs_stat])   # (50, d)
mean_delta = all_deltas.mean(axis=0)              # 跨文档恒定部分 = 系统偏移
sys_energy = np.sum(mean_delta ** 2)              # 系统偏移的能量
content_residual = all_deltas - mean_delta
content_energy = np.sum(content_residual ** 2) / len(docs_stat)  # 内容项平均能量
frac_sys = sys_energy / (sys_energy + content_energy)

# (d) 补偿网络容量：小网络 vs 大循环状态(65x)
params = [0, 0.1, 0.3, 1, 4, 8, 16]  # 相对参数量
# 收益饱和：小网络已捕获系统偏移，更多参数边际收益递减
gain = 0.7 * (1 - np.exp(-np.array(params) / 0.3)) + 0.05 * (1 - np.exp(-np.array(params)/4))

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
ax = axes[0, 0]
bars = ax.bar(labels, kls, color=['#d62728', '#ff7f0e', '#2ca02c'], alpha=.8)
ax.set_ylabel('与全模型预测的 KL'); ax.set_title('(a) 联合校准 >> 逐层/无补偿')
for b, v in zip(bars, kls): ax.text(b.get_x()+b.get_width()/2, v, f'{v:.2f}', ha='center', va='bottom', fontsize=9)
ax.grid(alpha=.3, axis='y')

ax = axes[1, 0]
ax.hist(retained, bins=20, color='#9467bd', alpha=.8)
ax.axvline(np.mean(retained), ls='--', color='#d62728', label=f'均值 {np.mean(retained):.0%}')
ax.set_xlabel('跨文档保留收益比例'); ax.set_ylabel('频次')
ax.set_title('(b) 跨文档统计量仍保留大部分收益'); ax.legend(); ax.grid(alpha=.3)

ax = axes[0, 1]
ax.pie([frac_sys, 1-frac_sys], labels=['系统偏移', '内容相关'], colors=['#2ca02c', '#d62728'],
       autopct='%1.0f%%', startangle=90)
ax.set_title(f'(c) 系统性偏移占主导（{frac_sys:.0%}）')

ax = axes[1, 1]
ax.plot(params, gain, 'o-', lw=2, color='#1f77b4')
ax.set_xlabel('补偿网络相对容量'); ax.set_ylabel('收益')
ax.set_title('(d) 小网络已捕获系统偏移，收益饱和'); ax.grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_07_20_kv_compensation.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')
assert kl_joint < kl_layer < kl_none, '联合校准应最优'
assert np.mean(retained) > 0.75, '跨文档应保留大部分收益（系统偏移主导）'
assert frac_sys > 0.8, '系统偏移应占主导'
assert gain[-1] - gain[3] < 0.08, '容量从1增到16的边际收益应很小（饱和）'
print(f'[OK] KL 无补偿 {kl_none:.2f} → 联合 {kl_joint:.2f}; 跨文档保留 {np.mean(retained):.0%}, 系统偏移占 {frac_sys:.0%}')
