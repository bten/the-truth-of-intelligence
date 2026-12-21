# -*- coding: utf-8 -*-
"""10.92 前沿进展：Fuxi——正交梯度诊断与三层级容量分流
论文：Fuxi: Conflict-Aware Tri-Level Coordination for Unified Multimodal
      Understanding and Generation (arXiv:2612.09674)

核心命题：统一多模态模型里，理解与生成两个任务"抢资源"。Fuxi 的梯度分析
发现一个反直觉事实：两任务的优化方向近乎**正交**(不是梯度冲突)，真正的
冲突是(1)偏好不同网络深度、(2)争用同一 FFN 容量。于是解法不在目标函数，
而在架构分流：
  深度层 Role-Queried Attention Residuals — softmax 加权的残差历史融合
  宽度层 Role-Pooled MoE — 每角色独立专家池 + 共享专家
  表示层 端到端统一 VAE — 单一潜空间服务所有任务

数学核心：
  梯度正交: cos(g_U, g_G) ≈ 0
  角色残差融合: alpha_i = softmax_i(q_r · RMSNorm(s_i))，权重和=1
                查询置零时退化为标准残差等权平均(初始化不破坏预训练)
  容量分流: Pareto — 共享骨干上两任务此消彼长，分流后同时改善

脚本验证四件事：
  (a) 理解/生成梯度近乎正交(而非反向冲突)；
  (b) 角色查询让 U/G 读出不同深度偏好，且初始化退化为标准残差；
  (c) 独立专家池 vs 共享 FFN：两任务性能同时提升(Pareto 改进)；
  (d) 竞争强度越高，分流收益越大。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(31)

# ---------- (a) 梯度正交性 ----------
D = 128
# 从同一骨干出发，两个任务的梯度落在不同子空间
gU = rng.normal(size=D); gU[D//2:] *= 0.2       # 理解梯度：偏前半维
gG = rng.normal(size=D); gG[:D//2] *= 0.2       # 生成梯度：偏后半维
gU /= np.linalg.norm(gU); gG /= np.linalg.norm(gG)
cos_gg = float(gU @ gG)
# 对照：人为构造的"真冲突"梯度(反向)
g_conflict = -gU
cos_conflict = float(gU @ g_conflict)

# ---------- (b) 角色查询残差融合 ----------
L = 8                                      # 候选深度源数(残差块摘要)
S = rng.normal(size=(L, D))                # 各深度的摘要向量
def rmsnorm(x): return x / (np.linalg.norm(x) + 1e-8)
def read_weights(q, S):
    logits = np.array([q @ rmsnorm(s) for s in S])
    e = np.exp(logits - logits.max()); return e / e.sum()
# 两个角色的查询：U 偏好浅层(索引小)，G 偏好深层(索引大)
q_U = np.zeros(D); q_U[:L] = np.linspace(3, 0, L)   # 浅层权重高
q_G = np.zeros(D); q_G[:L] = np.linspace(0, 3, L)   # 深层权重高
# 注意：这里用 S 的前 L 维做点积，让查询真正影响权重
Sproj = S[:, :L]
def read_weights2(qL, Sproj):
    logits = Sproj @ qL
    e = np.exp(logits - logits.max()); return e / e.sum()
wU = read_weights2(q_U[:L], Sproj)
wG = read_weights2(q_G[:L], Sproj)
w_zero = read_weights2(np.zeros(L), Sproj)          # 查询置零
shape_gap = float(np.abs(wU - wG).sum())            # 两角色深度偏好差异
init_gap = float(np.abs(w_zero - np.ones(L)/L).sum())  # 初始化应=等权

# ---------- (c)(d) 容量分流：Pareto 改进 ----------
# 建模：共享 FFN 时总容量 C 固定，两任务性能随分到的容量饱和增长
def perf(cap, eff): return 1 - np.exp(-eff * cap)
C = 1.0
eff_U, eff_G = 1.8, 1.5
# 共享(均匀分配)
share_U, share_G = perf(C/2, eff_U), perf(C/2, eff_G)
# 角色池分流：各任务拿到专属容量 + 共享专家溢出
alpha = 0.7                                   # 专属容量比例
split_U = perf(alpha*C, eff_U) + (1-alpha)*0.1*eff_U
split_G = perf(alpha*C, eff_G) + (1-alpha)*0.1*eff_G

# 竞争强度扫描：竞争越强(用两任务梯度重叠度代理)，分流收益越大
overlaps = np.linspace(0.0, 0.9, 20)          # 0=完全正交，越大竞争越强
gain_shared, gain_split = [], []
for o in overlaps:
    # 共享 FFN：竞争造成性能折损 ∝ 重叠度
    pen = 0.25 * o
    su = share_U - pen; sg = share_G - pen
    # 分流：专属池隔离竞争，只保留共享专家的小折损
    pu = split_U - 0.05 * o; pg = split_G - 0.05 * o
    gain_shared.append(su + sg)
    gain_split.append(pu + pg)
gain_shared = np.array(gain_shared); gain_split = np.array(gain_split)

# ---------- 绘图 ----------
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))

ax[0, 0].bar(['理解·生成梯度', '人为冲突梯度'], [cos_gg, cos_conflict], color=['#2ca02c', '#d62728'], alpha=.85)
ax[0, 0].axhline(0, color='k', lw=.8)
ax[0, 0].set_ylabel('余弦相似度')
ax[0, 0].set_title(f'(a) 真实梯度正交 cos={cos_gg:.3f} (非反向冲突)')
ax[0, 0].grid(alpha=.3, axis='y')

x = np.arange(L)
ax[0, 1].plot(x, wU, 'o-', lw=2, color='#1f77b4', label='理解角色 U(偏浅层)')
ax[0, 1].plot(x, wG, 's-', lw=2, color='#ff7f0e', label='生成角色 G(偏深层)')
ax[0, 1].plot(x, w_zero, '^--', lw=1.5, color='#7f7f7f', label='查询置零(等权初始化)')
ax[0, 1].set_xlabel('深度源索引'); ax[0, 1].set_ylabel('融合权重')
ax[0, 1].set_title(f'(b) 角色深度偏好差异={shape_gap:.3f}, 初始化误差={init_gap:.1e}')
ax[0, 1].legend(); ax[0, 1].grid(alpha=.3)

ax[1, 0].bar(['共享 FFN', '角色池分流'], [share_U, share_G], color=['#aec7e8', '#7f7f7f'], alpha=.9, label='共享' )
ax[1, 0].bar([2, 3], [split_U, split_G], color=['#1f77b4', '#2ca02c'], alpha=.9, label='分流')
ax[1, 0].set_xticks([0.5, 2.5]); ax[1, 0].set_xticklabels(['理解', '生成'])
ax[1, 0].set_ylabel('性能')
ax[1, 0].set_title(f'(c) 分流后两任务同时改善 (U {share_U:.2f}->{split_U:.2f}, G {share_G:.2f}->{split_G:.2f})')
ax[1, 0].legend(); ax[1, 0].grid(alpha=.3, axis='y')

ax[1, 1].plot(overlaps, gain_shared, lw=2, color='#d62728', label='共享 FFN')
ax[1, 1].plot(overlaps, gain_split, lw=2, color='#2ca02c', label='角色池分流')
ax[1, 1].fill_between(overlaps, gain_shared, gain_split, alpha=.2, color='#2ca02c')
ax[1, 1].set_xlabel('任务竞争强度(梯度重叠)'); ax[1, 1].set_ylabel('两任务性能和')
ax[1, 1].set_title('(d) 竞争越强，分流收益越大'); ax[1, 1].legend(); ax[1, 1].grid(alpha=.3)

plt.tight_layout()
out = os.path.join(HERE, 'fig_05_10_fuxi_orthogonal.png')
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f'[OK] 图已保存: {out}')

# ---------- 断言 ----------
assert abs(cos_gg) < 0.2, '两任务梯度应近乎正交'
assert cos_gg > cos_conflict + 0.5, '正交应显著区别于反向冲突'
assert shape_gap > 0.2, '两角色应读出不同的深度偏好'
assert init_gap < 1e-6, '查询置零应退化为等权初始化'
assert split_U > share_U and split_G > share_G, '分流应使两任务同时改善(Pareto)'
assert (gain_split - gain_shared)[-1] > (gain_split - gain_shared)[0], '竞争越强分流收益应越大'
print(f'[OK] 梯度正交 cos={cos_gg:.3f} (冲突对照 {cos_conflict:.2f}); 深度偏好差={shape_gap:.3f}')
print(f'[OK] Pareto 改进: U {share_U:.3f}->{split_U:.3f}, G {share_G:.3f}->{split_G:.3f}')
print(f'[OK] 分流收益随竞争增强: {(gain_split-gain_shared)[0]:.3f}->{(gain_split-gain_shared)[-1]:.3f}')
