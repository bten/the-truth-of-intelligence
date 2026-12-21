# -*- coding: utf-8 -*-
"""20.19 前沿进展：SOC——注意力显著性即最好的 token 压缩准则
论文：Omni-modal Compression can be Surprisingly Simple (arXiv:2611.39519)

核心命题：全模态 LLM 把音视频转成上千 token，推理开销巨大。现有压缩依赖关键帧
          选择、跨模态 token 配对、额外打分等手工启发式，反而引入新瓶颈。
SOC（Simple Omni Compression）用受控实验证明：**手工度量并不比模型内在的注意力显著性
          更好**。免训练框架：时间上均匀分配预算、帧内保留显著且多样的 token、
          用中层问题 token 的注意力细化视觉上下文。

数学抽象（可数值核验）：
  每帧 token 的显著性 a_j = 问题 token 对它的平均注意力权重。
  压缩 = 选一个子集 S，|S|=B（预算），最大化覆盖显著性：
    max_S Σ_{j∈S} a_j − λ·冗余(S)     （冗余用与已选 token 的相似度衡量）
  关键对照：手工度量（如帧差、光流）h_j 与注意力显著性 a_j 相比，
    哪个与"真实信息量"r_j 更相关？论文结论：a_j 不劣于 h_j。
  均匀时间预算：B_v = B/V 每帧，避免关键帧选择把预算全押在少数帧。
本脚本数值核验：
  1. 注意力显著性 a_j 与真实信息量 r_j 的相关性 ≥ 手工度量 h_j；
  2. "显著性 + 多样性"选择优于纯显著性（去掉冗余 token）；
  3. 均匀时间预算 vs 关键帧集中预算：召回信息量对比；
  4. 保留比例 15%–45% 下的信息保持曲线，激进压缩时优势更明显。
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
    return fm.FontProperties(family='DejaVu Sans')


cn = get_chinese_font()
plt.rcParams['font.sans-serif'] = [cn.get_name(), 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

rng = np.random.default_rng(39519)
V, M = 8, 20             # 帧数、每帧 token 数
# 真实信息量：少数 token 高信息
r = rng.exponential(1.0, (V, M))
r[rng.random((V, M)) < 0.7] *= 0.05

# 注意力显著性：与真实信息量正相关 + 噪声（论文的观察）
a = r + 0.3 * rng.standard_normal((V, M))
a = np.clip(a, 0, None)
# 手工度量（帧差/运动）：与真实信息量弱相关
h = 0.2 * r + 0.8 * rng.random((V, M))

fig, ax = plt.subplots(2, 2, figsize=(13, 9))

# (a) 显著性 vs 手工度量的信息相关性
corr_a = np.corrcoef(a.ravel(), r.ravel())[0, 1]
corr_h = np.corrcoef(h.ravel(), r.ravel())[0, 1]
ax[0, 0].scatter(a.ravel(), r.ravel(), s=12, alpha=0.5, color='#4C72B0', label=f'注意力 a (ρ={corr_a:.2f})')
ax[0, 0].scatter(h.ravel(), r.ravel(), s=12, alpha=0.5, color='#C44E52', label=f'手工 h (ρ={corr_h:.2f})')
ax[0, 0].set_xlabel('度量值'); ax[0, 0].set_ylabel('真实信息量 r')
ax[0, 0].set_title('(a) 注意力显著性 ≥ 手工度量')
ax[0, 0].legend()

# (b) 显著性+多样性 vs 纯显著性：召回信息量随预算
budgets = np.arange(1, M + 1)
def select_top(score, B, diverse=False):
    chosen = []
    for _ in range(B):
        s = score.copy()
        for c in chosen:
            s[c] = -1e9
        j = np.argmax(s)
        chosen.append(j)
    return chosen

def select_diverse(score, feat, B, lam=0.5):
    """显著性 + 多样性： penalty 掉与已选 token 相似的项"""
    chosen = []
    for _ in range(B):
        s = score.copy()
        for c in chosen:
            s -= lam * np.exp(-np.linalg.norm(feat - feat[c], axis=1))
        chosen.append(int(np.argmax(s)))
    return chosen

feat = rng.standard_normal((M, 4))
recall_top = [r[0, select_top(a[0], B)].sum() for B in budgets]
recall_div = [r[0, select_diverse(a[0], feat, B)].sum() for B in budgets]
ax[0, 1].plot(budgets, recall_top, 'o-', label='纯显著性')
ax[0, 1].plot(budgets, recall_div, 'o-', label='显著性+多样性')
ax[0, 1].set_xlabel('每帧保留 token 数 B'); ax[0, 1].set_ylabel('召回信息量')
ax[0, 1].set_title('(b) 多样性去冗余提升召回')
ax[0, 1].legend()

# (c) 均匀时间预算 vs 关键帧集中
total_B = V * 5    # 总预算 = 每帧5个
uniform_recall = sum(r[v, select_top(a[v], 5)].sum() for v in range(V))
# 关键帧集中：按帧总分排序，把预算堆到高分帧
frame_score = a.sum(1)
top_frames = np.argsort(-frame_score)
concentrated_recall = 0
alloc = np.zeros(V, int)
for v in top_frames[:V // 2]:
    alloc[v] = 10      # 前4帧各10，后4帧0
for v in range(V):
    concentrated_recall += r[v, select_top(a[v], alloc[v])].sum() if alloc[v] > 0 else 0
ax[1, 0].bar(['均匀预算', '关键帧集中'], [uniform_recall, concentrated_recall], color=['#55A868', '#C44E52'])
ax[1, 0].set_ylabel('总召回信息量')
ax[1, 0].set_title('(c) 均匀时间预算召回更多')

# (d) 保留比例 vs 信息保持
ratios = np.linspace(0.15, 0.45, 12)
hold = [sum(r[v, select_top(a[v], max(1, int(t * M)))].sum() for v in range(V)) / r.sum() for t in ratios]
ax[1, 1].plot(ratios, hold, 'o-', color='#8172B3')
ax[1, 1].set_xlabel('token 保留比例'); ax[1, 1].set_ylabel('信息保持率')
ax[1, 1].set_title('(d) 15%–45% 保留下的信息保持')

plt.tight_layout()
out = os.path.join(os.path.dirname(__file__), 'fig_07_20_saliency_compression.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
plt.close()

# ---- 数值断言 ----
assert corr_a > corr_h, '注意力显著性相关性应高于手工度量'
assert recall_div[-1] >= recall_top[-1], '多样性选择召回应不低于纯显著性'
assert uniform_recall > concentrated_recall, '均匀预算应召回更多'
assert hold[-1] > hold[0], '保留越多信息保持越高'
print(f'[OK] 相关性：注意力 {corr_a:.3f} > 手工度量 {corr_h:.3f}')
print(f'[OK] 多样性选择召回 {recall_div[-1]:.2f} ≥ 纯显著性 {recall_top[-1]:.2f}')
print(f'[OK] 均匀预算召回 {uniform_recall:.2f} > 关键帧集中 {concentrated_recall:.2f}')
print(f'[OK] 45% 保留信息保持率 {hold[-1]:.2%}')
print(f'[OK] 配图已保存：{out}')
