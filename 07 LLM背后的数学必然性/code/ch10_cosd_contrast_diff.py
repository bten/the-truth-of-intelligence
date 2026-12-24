"""8.2.14 CoSD: 消息无关加性混淆项的对照差分消去（教学验算）。
来源 arXiv:2612.35151
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(20261224)
N = 400
# 响应的潜在质量与长度决定消息无关的混淆项 c(y)
quality = rng.normal(0, 1, N)
length = rng.uniform(0, 1, N)
c_y = 0.70 * quality + 0.40 * length          # 空模板也诱发
# 真实的用户反馈信号 g(y,m)（纯消息相关）
m_feat = rng.normal(size=(N, 3))
beta = np.array([0.8, -0.5, 0.6])
g_true = m_feat @ beta
# 空模板 m0 的分数变化 = c(y) + 噪声
delta_empty = c_y + rng.normal(0, 0.05, N)
# 一般有信息消息
delta_msg = c_y + g_true + rng.normal(0, 0.08, N)

# ---------- (a) 空模板诱发系统性偏移 ----------
# c(y) 是响应依赖的加性项，其均值可近零，但 RMS 显著非零（空模板也诱发）
assert np.sqrt(np.mean(delta_empty ** 2)) > 0.30
assert np.corrcoef(delta_empty, quality)[0, 1] > 0.75
slope = np.polyfit(length, delta_empty, 1)[0]
assert slope > 0.25

# ---------- (b) 对照差分消去 c(y) ----------
M = 8
ref = np.array([c_y + rng.normal(0, 0.05, N) for _ in range(M)])
ref_mean = ref.mean(axis=0)
naive = delta_msg
contrast = delta_msg - ref_mean
bias_naive = np.mean(np.abs(naive - g_true))
bias_contrast = np.mean(np.abs(contrast - g_true))
corr_naive = np.corrcoef(naive, g_true)[0, 1]
corr_contrast = np.corrcoef(contrast, g_true)[0, 1]
assert bias_contrast < 0.15 * bias_naive
assert corr_contrast > corr_naive

# ---------- (c) 参考消息数 M 对偏差/方差的权衡 ----------
Ms = np.array([1, 2, 4, 8, 16, 32])
bias_curve, var_curve = [], []
for m in Ms:
    r = np.array([c_y + rng.normal(0, 0.05, N) for _ in range(m)]).mean(axis=0)
    d = delta_msg - r
    bias_curve.append(np.sqrt(np.mean((d - g_true) ** 2)))
    var_curve.append(float(np.var(d - g_true)))
bias_curve = np.array(bias_curve); var_curve = np.array(var_curve)
assert bias_curve[-1] < bias_naive and np.all(np.diff(bias_curve) <= 0.02)

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout='constrained')
axes[0].scatter(length, delta_empty, s=10, alpha=.45, color='#db753a')
xs = np.linspace(0, 1, 20)
axes[0].plot(xs, np.polyval(np.polyfit(length, delta_empty, 1), xs), color='#166075', lw=2)
axes[0].set(xlabel='Response length', ylabel='Delta s(y, empty)', title='(a) Empty template confound')

axes[1].scatter(g_true, naive, s=8, alpha=.3, color='#777777', label='direct')
axes[1].scatter(g_true, contrast, s=8, alpha=.35, color='#db753a', label='contrast diff')
axes[1].set(xlabel='True feedback g(y,m)', ylabel='Estimated signal', title='(b) Nuisance cancellation')
axes[1].legend()

axes[2].plot(Ms, bias_curve, 'o-', color='#166075', label='RMSE')
axes[2].axhline(np.sqrt(np.mean((naive - g_true) ** 2)), ls='--', color='#777777', label='direct RMSE')
axes[2].set(xlabel='Reference messages M', ylabel='RMSE', title='(c) More references, lower error')
axes[2].legend(); axes[2].grid(alpha=.3)

fig.savefig(Path(__file__).with_name('fig_07_10_cosd_contrast_diff.png'), dpi=150)
print('[OK] empty-template slope:', round(slope, 3), 'corr with quality:', round(np.corrcoef(delta_empty, quality)[0,1], 3))
print('[OK] RMSE:', round(bias_naive, 3), '->', round(bias_contrast, 3), 'corr:', round(corr_naive, 3), '->', round(corr_contrast, 3))
print('[OK] M=32 RMSE:', round(bias_curve[-1], 3))
