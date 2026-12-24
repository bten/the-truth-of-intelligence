"""8.4.9 SDP: 评审团共享发散与 Spearman 衰减校正（教学验算）。
来源 arXiv:2612.36354
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(20261224)
N = 600

def rankdata(x):
    order = np.argsort(x, kind='stable')
    r = np.empty_like(x, dtype=float)
    r[order] = np.arange(len(x), dtype=float)
    return r

def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])

def panel_stats(shared_w=1.0, ind_w=0.7, J=5, noise_h=1.0):
    truth = rng.normal(size=N)
    bias = shared_w * rng.normal(size=N)          # 评审团共享偏置（与人类偏好无关）
    Jscore = np.array([truth + bias + ind_w * rng.normal(size=N) for _ in range(J)])
    H = truth + noise_h * rng.normal(size=N)
    panel = Jscore.mean(axis=0)
    r_JH = spearman(panel, H)
    # 评委间一致性：随机拆两半的相关
    r_JJ = spearman(Jscore[:J//2].mean(axis=0), Jscore[J//2:].mean(axis=0))
    rho_corr = r_JH / np.sqrt(max(r_JJ, 1e-9))
    sdp = 1.0 - np.clip(rho_corr, -1, 1) ** 2
    return r_JJ, r_JH, rho_corr, sdp

# ---------- (a) 高一致 ≠ 低共享发散 ----------
r_JJ, r_JH, rho_corr, sdp = panel_stats(shared_w=1.4, ind_w=0.5)
assert r_JJ > 0.75 and sdp > 0.25

# ---------- (b) 增加评委数只降个体噪声，不降共享偏置 ----------
Js = np.array([2, 4, 8, 16, 32])
sdp_J, agree_J = [], []
for j in Js:
    a, b, c, s = panel_stats(shared_w=1.4, ind_w=0.5, J=j)
    sdp_J.append(s); agree_J.append(a)
sdp_J = np.array(sdp_J); agree_J = np.array(agree_J)
assert sdp_J[-1] > 0.4 * sdp_J[0]      # 共享偏置无法靠加评委消掉
assert agree_J[-1] > agree_J[0]

# ---------- (c) 共享偏置强度扫描 ----------
ws = np.linspace(0, 2.0, 11)
sdp_w, agree_w = [], []
for w in ws:
    a, b, c, s = panel_stats(shared_w=w, ind_w=0.5)
    sdp_w.append(s); agree_w.append(a)
sdp_w = np.array(sdp_w); agree_w = np.array(agree_w)
assert sdp_w[-1] > sdp_w[0] + 0.35

# ---------- 绘图 ----------
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
axes[0].plot(Js, agree_J, 'o-', color='#166075', label='Inter-judge agreement')
axes[0].plot(Js, sdp_J, 's--', color='#db753a', label='SDP')
axes[0].set(xlabel='Number of judges J', ylabel='Value', title='(a) More judges: agreement up, SDP persists')
axes[0].legend(); axes[0].grid(alpha=.3)

axes[1].plot(ws, agree_w, 'o-', color='#166075', label='Inter-judge agreement')
axes[1].plot(ws, sdp_w, 's--', color='#db753a', label='SDP')
axes[1].set(xlabel='Shared bias strength', ylabel='Value', title='(b) Shared divergence grows with bias')
axes[1].legend(); axes[1].grid(alpha=.3)

fig.savefig(Path(__file__).with_name('fig_04_10_sdp_panel_divergence.png'), dpi=150)
print('[OK] agreement:', round(r_JJ, 3), 'rho_corr:', round(rho_corr, 3), 'SDP:', round(sdp, 3))
print('[OK] J=2->32 SDP:', round(sdp_J[0], 3), '->', round(sdp_J[-1], 3))
print('[OK] shared bias 0->2 SDP:', round(sdp_w[0], 3), '->', round(sdp_w[-1], 3))
