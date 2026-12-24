"""4.1.5 Video-CER: 反事实充分性与必要性奖励的可分性（教学验算）。
来源 arXiv:2612.16076
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(20261224)
N, E = 300, 8
# 答案由两个关键片段支撑；其余为相关但非必要片段
critical = {2, 5}
corr = np.array([0.65 if j in critical else (0.95 if j in {1, 6} else 0.20) for j in range(E)])
# P(a | e)：只保留片段 e 时答案概率
p_suf = np.where(np.isin(np.arange(E), list(critical)), 0.86, corr * 0.55)
# P(a | E \ e)：移除片段 e 后答案概率；移除关键片段会显著掉分
p_drop = np.array([0.28 if j in critical else 0.80 for j in range(E)])
p_full = 0.82
r_nec = p_full - p_drop
r_suf = p_suf
# 相关注意力（共现频率）——无法区分关键与相关片段
attn = corr + 0.02 * rng.normal(size=E)

assert r_suf[list(critical)].mean() > r_suf[[j for j in range(E) if j not in critical]].mean() + 0.25
assert r_nec[list(critical)].mean() > r_nec[[j for j in range(E) if j not in critical]].mean() + 0.35
assert np.corrcoef((r_suf + r_nec) / 2, attn)[0, 1] < np.corrcoef((r_suf + r_nec) / 2, corr)[0, 1]

# GRPO 群相对优势：同一问题下采样 G 个引用集合，奖励减去组均值
G = 16
def sample_cite(p):
    return rng.binomial(1, np.clip(p, 0, 1))
R_cer, R_attn, R_qa = [], [], []
for g in range(G):
    c = sample_cite(0.75 * (r_suf + r_nec) / 2)
    R_cer.append(float((c * (r_suf + r_nec)).sum()))
    R_attn.append(float((c * attn).sum()))
    R_qa.append(float(rng.binomial(1, 0.5)))
def adv(R):
    R = np.array(R); return (R - R.mean()) / (R.std() + 1e-9)
a_cer, a_attn, a_qa = adv(R_cer), adv(R_attn), adv(R_qa)
# 反事实奖励群优势与注意力驱动优势同向，纯 QA 成败标签的群优势与片段定位无关
assert np.corrcoef(a_cer, a_attn)[0, 1] > 0.5
assert abs(np.corrcoef(a_qa, a_cer)[0, 1]) < 0.6

# 定位精度：综合奖励排序的 top-2 命中关键片段的比例
score_cer = (r_suf + r_nec) / 2
hit_cer = len(set(np.argsort(-score_cer)[:2]) & critical) / 2
hit_attn = len(set(np.argsort(-attn)[:2]) & critical) / 2
assert hit_cer > hit_attn

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), layout='constrained')
x = np.arange(E)
axes[0].bar(x - 0.18, r_suf, 0.36, color='#166075', label='sufficiency P(a|e)')
axes[0].bar(x + 0.18, r_nec, 0.36, color='#db753a', label='necessity P(a)-P(a|E-e)')
axes[0].set(xlabel='Clip index', ylabel='Counterfactual reward', title='(a) Sufficiency & necessity')
axes[0].legend(); axes[0].grid(alpha=.3, axis='y')
axes[1].bar(['attention', 'counterfactual'], [hit_attn, hit_cer], color=['#777777', '#166075'])
axes[1].set(ylim=(0, 1.05), ylabel='Top-2 critical hit rate', title='(b) Grounding precision')
axes[1].grid(alpha=.3, axis='y')

fig.savefig(Path(__file__).with_name('fig_02_04_video_cer.png'), dpi=150)
print('[OK] critical vs non-critical reward:', round(score_cer[list(critical)].mean(), 3), '>',
      round(score_cer[[j for j in range(E) if j not in critical]].mean(), 3))
print('[OK] top-2 hit attention/counterfactual:', round(hit_attn, 2), round(hit_cer, 2))
