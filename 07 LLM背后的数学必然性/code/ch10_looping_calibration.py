"""5.5.13 Looping: 循环深度的选择性降置信与 Brier 分解（教学验算）。
来源 arXiv:2612.36998
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(20261224)
N = 1200
y = rng.binomial(1, 0.5, N)
signal = np.where(y == 1, 1.0, -1.0) + rng.normal(0, 0.9, N)
# 循环隐状态 h^{(t+1)} = F(h^{(t)})：向真值收缩，同时叠加噪声
def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

def probs_loop(T, gain=0.45):
    h = np.zeros(N)
    for t in range(T):
        h = (1 - gain) * h + gain * signal
    return sigmoid(1.6 * h)

def probs_cot(T, gain=0.45):
    # CoT 显式生成中间 token：在多步表示上进一步锐化 logit，同时抬高正确与错误回答的自评置信度
    p = np.clip(probs_loop(T, gain), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)) * (1 + 0.85 * np.log1p(T))
    return sigmoid(logit)

def brier(p, y):
    return float(np.mean((p - y) ** 2))
def ece(p, y, bins=10):
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))
def brier_decomp(p, y):
    unc = float(np.mean(y) * (1 - np.mean(y)))
    # Brier = Cal - Ref + Unc  ==> Cal - Ref = Brier - Unc
    return brier(p, y), brier(p, y) - unc, unc

Ts = np.array([1, 2, 4, 8, 16])
p_wrong, p_right, ece_loop, brier_loop = [], [], [], []
for T in Ts:
    p = probs_loop(T)
    p_wrong.append(float(p[y == 0].mean()))
    p_right.append(float(p[y == 1].mean()))
    ece_loop.append(ece(p, y)); brier_loop.append(brier(p, y))
p_wrong = np.array(p_wrong); p_right = np.array(p_right)
ece_loop = np.array(ece_loop); brier_loop = np.array(brier_loop)
assert p_wrong[-1] < p_wrong[0] - 0.10
assert p_right[-1] > p_right[0] + 0.10
assert ece_loop[-1] < ece_loop[0] and np.all(np.diff(ece_loop) <= 0)
assert brier_loop[-1] < brier_loop[0]

# 循环 vs CoT：自评置信度 = max(p, 1-p)（对自己答案的把握）
# 循环使错误样本收缩到 0.5 附近并压低其自评置信度；CoT 锐化 logit 会同时抬高两类样本的自评置信度
p_loop8 = probs_loop(8)
p_cot8 = probs_cot(8)
conf = lambda p: np.maximum(p, 1 - p)
assert conf(p_cot8)[y == 0].mean() > conf(p_loop8)[y == 0].mean()
assert conf(p_cot8)[y == 1].mean() > conf(p_loop8)[y == 1].mean()
b_l, cal_ref_l, unc = brier_decomp(p_loop8, y)
b_c, cal_ref_c, _ = brier_decomp(p_cot8, y)
assert b_l < b_c and cal_ref_l < cal_ref_c

# 单位算力：循环步数 ~ 前向次数，CoT 额外生成 token
cost_loop, cost_cot = 8.0, 8.0 + 24 * 0.25
assert (b_l - b_c) / cost_loop < 0  # 循环收益为正

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout='constrained')
axes[0].plot(Ts, p_right, 'o-', color='#166075', label='P(yes)|correct')
axes[0].plot(Ts, p_wrong, 's--', color='#db753a', label='P(yes)|wrong')
axes[0].set(xlabel='Loop depth T', ylabel='Mean confidence', title='(a) Selective compression')
axes[0].legend(); axes[0].grid(alpha=.3)

axes[1].plot(Ts, ece_loop, 'o-', color='#166075', label='ECE')
axes[1].plot(Ts, brier_loop, 's--', color='#db753a', label='Brier')
axes[1].set(xlabel='Loop depth T', ylabel='Calibration error', title='(b) Calibration improves')
axes[1].legend(); axes[1].grid(alpha=.3)

axes[2].bar(['Loop T=8', 'CoT 24 tok'], [b_l, b_c], color=['#47a18a', '#db753a'])
axes[2].set(ylabel='Brier score', title='(c) Loop vs CoT at comparable compute')
axes[2].grid(alpha=.3, axis='y')

fig.savefig(Path(__file__).with_name('fig_07_10_looping_calibration.png'), dpi=150)
print('[OK] wrong confidence:', round(p_wrong[0], 3), '->', round(p_wrong[-1], 3))
print('[OK] ECE:', round(ece_loop[0], 3), '->', round(ece_loop[-1], 3), 'Brier:', round(brier_loop[0], 3), '->', round(brier_loop[-1], 3))
print('[OK] Brier loop vs CoT:', round(b_l, 3), '<', round(b_c, 3))
