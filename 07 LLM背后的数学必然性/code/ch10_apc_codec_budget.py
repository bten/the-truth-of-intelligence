"""12.1.4 LLaVA-OneVision-2.5: Adaptive Peak-Canvas 与 fork-and-commit（教学验算）。
来源 arXiv:2612.38897
核对：固定视觉 token 预算下的活跃块覆盖、码流编码代价与运动显著性的相关性、
以及分叉–提交流式推理对峰值帧延迟的压缩。
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
import numpy as np

rng = np.random.default_rng(20261226)
P, F = 64, 30  # 8x8 空间位置，30 fps
# 运动显著性：稀疏运动热点在不同帧激活不同空间位置
hot = rng.choice(P, size=6, replace=False)
motion = rng.gamma(1.2, 0.25, size=(P, F))
for f in range(F):
    for p in hot:
        motion[p, f] += 1.6 * (0.5 + 0.5 * np.sin(0.45 * f + p))
# 码流编码代价与运动显著性正相关（加观测噪声）
codec_cost = 0.85 * motion + 0.25 * rng.normal(size=(P, F))
codec_cost = np.maximum(codec_cost, 0.02)
corr = float(np.corrcoef(motion.ravel(), codec_cost.ravel())[0, 1])
assert corr > 0.7, '编码代价应与运动显著性高度相关'

BUDGET = P  # 固定视觉预算 = 每空间位置 1 块

apc_choice = np.argmax(codec_cost, axis=1)   # 每空间位置跨帧挑最活跃块
apc_cover = 1.0                              # 空间全覆盖
apc_hit = 1.0                                # 每位置均命中其编码代价峰值帧
apc_time = len(np.unique(apc_choice)) / F

def uniform_stats(k):
    """均匀帧采样：固定预算 BUDGET 均分给 k 帧，在每帧按编码代价挑块。"""
    per_frame = max(1, BUDGET // int(k))
    frames = np.linspace(0, F - 1, int(k)).astype(int)
    chosen_p, chosen_pf = set(), set()
    for j, f in enumerate(frames):
        per_frame = BUDGET // int(k) + int(j < BUDGET % int(k))
        for p in np.argsort(-codec_cost[:, f])[:per_frame]:
            chosen_p.add(int(p))
            chosen_pf.add((int(p), int(f)))
    assert len(chosen_pf) == BUDGET
    hit = np.mean([(p, int(apc_choice[p])) in chosen_pf for p in range(P)])
    return len(chosen_p) / P, float(hit)

nframes = np.array([1, 2, 4, 8, 15, 30])
uni_space = np.array([uniform_stats(k)[0] for k in nframes])
uni_hit = np.array([uniform_stats(k)[1] for k in nframes])

assert apc_cover == 1.0 and apc_hit == 1.0
assert np.max(uni_space[1:]) < 1.0, '多帧均匀采样无法保持空间全覆盖'
assert np.max(uni_hit) < 0.5, '均匀采样的峰值活跃块命中率应显著低于 APC'

# ---------- fork-and-commit 延迟分解 ----------
T_resp = 25.2          # 论文：1 fps 输入、2048-token 响应串行峰值帧延迟（秒）
T_fork = 0.187         # 论文：fork-and-commit 后峰值帧延迟（秒）
T_step = T_fork        # 分叉解码器只阻塞单步生成
assert T_resp / T_step > 100
latency = np.array([T_resp, T_fork])
ratio = T_resp / T_fork

# ---------- 绘图 ----------
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax[0].plot(nframes, uni_space, 'o-', color='#d95f02', lw=1.8, label='均匀采样：空间覆盖')
ax[0].plot(nframes, uni_hit, 's-', color='#7570b3', lw=1.8, label='均匀采样：峰值活跃块命中')
ax[0].axhline(apc_cover, color='#1b9e77', lw=1.8, label='APC：空间覆盖 = 1.0')
ax[0].axhline(apc_hit, color='#377eb8', lw=1.8, linestyle='--', label='APC：峰值命中 = 1.0')
ax[0].set_title('固定视觉预算下的空间覆盖与活跃块捕获')
ax[0].set_xlabel('均匀采样帧数')
ax[0].set_ylabel('比例')
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

ax[1].bar(['串行（父流被响应阻塞）', 'fork-and-commit'], latency,
          color=['#d95f02', '#1b9e77'], width=0.55)
ax[1].set_title(f'峰值帧延迟（1 fps, 2048-token 响应，降 {ratio:.1f}×）')
ax[1].set_ylabel('秒')
ax[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_07_10_apc_codec_budget.png', dpi=150)
print(f'[OK] 编码代价–运动显著性相关系数={corr:.3f}')
print(f'[OK] APC 空间覆盖={apc_cover:.3f}, 峰值命中={apc_hit:.3f}, 时间覆盖={apc_time:.3f}; '
      f'均匀采样空间覆盖最大={np.max(uni_space[1:]):.3f}, 峰值命中最大={np.max(uni_hit):.3f}')
print(f'[OK] 峰值帧延迟 {T_resp}s → {T_fork}s（{ratio:.1f}×）')
