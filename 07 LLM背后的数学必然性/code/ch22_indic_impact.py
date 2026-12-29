"""12.1.5 Indic 语音技术报告里的三条可验算式：共识误差界、信道增益与 IMPACT 指标。
来源 https://huggingface.co/blog/kapturecx/solving-the-data-problem-for-indic-a-technical-rep"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# ---------- (a) 共识误差界 P(A、B 同时错且一致) <= p_A p_B q ----------
pA = pB = 0.15
q = np.linspace(0, 1, 201)
bound = pA * pB * q
q_star = 0.02 / (pA * pB)
print('p_A p_B =', round(pA * pB, 4), '| q* for 2%:', round(q_star, 3))

# ---------- (b) 信道增益：SNR = 10 log10(P_s g_v^2 / P_v)  =>  g_v = sqrt(P_s/(P_v 10^{SNR/10})) ----------
snr_db = np.linspace(-10, 30, 201)
ratio_ps_pv = 10.0
g_v = np.sqrt(ratio_ps_pv / (10 ** (snr_db / 10)))
snr_back = 10 * np.log10(ratio_ps_pv / g_v ** 2)
print('SNR round-trip max error (dB):', float(np.abs(snr_back - snr_db).max()))
assert np.abs(snr_back - snr_db).max() < 1e-9

# ---------- (c) IMPACT = 100 / (WER * log10 N) ----------
Ns = {'tiny': 39e6, 'base': 74e6, 'small': 244e6}
wer = np.linspace(0.02, 0.60, 200)
fig, axes = plt.subplots(1, 3, figsize=(12.8, 4), layout='constrained')
ax = axes[0]
ax.plot(q, bound * 100, color='#166075', label=r'$p_A p_B q$')
ax.axhline(2.0, ls='--', color='#c0392b', lw=1, label='2%')
ax.axvline(q_star, ls=':', color='#7f8c8d')
ax.annotate(f'q*={q_star:.2f}', (q_star, 2.0), textcoords='offset points', xytext=(6, 8), fontsize=9)
ax.set(xlabel='q = P(same wrong word | both wrong)', ylabel='bound on agreeing errors (%)',
       title=r'Consensus bound with $p_A=p_B=0.15$', ylim=(0, 5))
ax.legend(fontsize=8); ax.grid(alpha=.2)

ax = axes[1]
ax.plot(snr_db, g_v, color='#166075')
ax.set(xlabel='SNR (dB)', ylabel=r'noise gain $g_v$',
       title=r'$g_v=\sqrt{P_s/(P_v\,10^{\mathrm{SNR}/10})}$, $P_s/P_v=10$')
ax.grid(alpha=.2)

ax = axes[2]
for (name, N), c in zip(Ns.items(), ['#95a5a6', '#166075', '#db753a']):
    ax.plot(wer * 100, 100 / (wer * np.log10(N)), color=c, label=f'{name} (N={N/1e6:.0f}M)')
ax.set(xlabel='WER (%)', ylabel='IMPACT', ylim=(0, 400),
       title=r'IMPACT $=100/(\mathrm{WER}\,\log_{10}N)$')
ax.legend(fontsize=8); ax.grid(alpha=.2)

for a in axes:
    a.spines[['right', 'top']].set_visible(False)
fig.savefig(Path(__file__).with_name('fig_07_22_indic_impact.png'), dpi=150)

# ---------- 数值性质 ----------
for name, N in Ns.items():
    v = 100 / (0.10 * np.log10(N))
    print(name, 'N=%gM IMPACT(WER=10%%) = %.1f' % (N / 1e6, v))
v1 = 100 / (0.20 * np.log10(74e6)); v2 = 100 / (0.10 * np.log10(74e6))
assert abs(v2 / v1 - 2.0) < 1e-12
ratio = np.log10(244e6) / np.log10(122e6)
print('halving N factor:', round(float(ratio), 4))
print('saved fig_07_22_indic_impact.png')
