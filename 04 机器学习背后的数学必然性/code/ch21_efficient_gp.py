# -*- coding: utf-8 -*-
"""
Efficient GlobalPointer：把“抽取”与“分类”拆开，共享抽取参数
  原版： s_alpha(i,j) = (W_{q,alpha} h_i)^T (W_{k,alpha} h_j)，每种类型 2Dd 个参数；
  改进： s_alpha(i,j) = q_i^T k_j + w_alpha^T [q_i; k_i; q_j; k_j]，
        其中 q_i = W_q h_i, k_i = W_k h_i 对所有类型共享，每种类型只多 4d 个参数。
  本脚本对比参数量，并量化“不同类型打分矩阵共享大量结构”这一事实。

参考：苏剑林《Efficient GlobalPointer：少点参数，多点效果》
      https://spaces.ac.cn/archives/8877

运行：python ch21_efficient_gp.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FuncFormatter

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

D, d, n = 768, 64, 40
Ks = np.array([3, 5, 10, 20, 50, 100])

std_params = 2 * D * d * Ks
eff_params = 2 * D * d + 4 * d * Ks
crf_params = 2 * D * Ks

print('D=768, d=64：K=10 时标准版 %.0f 个参数，Efficient 版 %.0f 个（压缩 %.1f 倍），CRF 基线 %.0f'
      % (std_params[Ks == 10][0], eff_params[Ks == 10][0],
         std_params[Ks == 10][0] / eff_params[Ks == 10][0], crf_params[Ks == 10][0]))
print('K=3 时标准版 %.0f，Efficient 版 %.0f；K=100 时标准版 %.0f，Efficient 版 %.0f'
      % (std_params[0], eff_params[0], std_params[-1], eff_params[-1]))

# ---------- 打分矩阵的结构共享程度 ----------
rng = np.random.default_rng(8877)
n2, D2, d2, K2 = 40, 32, 8, 4
H = rng.normal(size=(n2, D2))
Wq, Wk = rng.normal(size=(D2, d2)) * 0.3, rng.normal(size=(D2, d2)) * 0.3
mask = np.triu(np.ones((n2, n2), dtype=bool))

S_std, S_eff = [], []
for a in range(K2):
    Aq = Wq + 0.6 * rng.normal(size=(D2, d2))          # 每种类型独立的投影
    Ak = Wk + 0.6 * rng.normal(size=(D2, d2))
    S_std.append((H @ Aq) @ (H @ Ak).T)
    Q, K = H @ Wq, H @ Wk
    w_a = rng.normal(size=4 * d2) * 0.3
    pair = np.concatenate([Q, K], axis=1)              # [q_i; k_i]
    w1, w2 = pair @ w_a[:2 * d2], pair @ w_a[2 * d2:]  # 首、尾各自的类型项
    S_eff.append(Q @ K.T + w1[:, None] + w2[None, :])


def mean_corr(mats):
    vals = []
    for a in range(len(mats)):
        for b in range(a + 1, len(mats)):
            x, y = mats[a][mask], mats[b][mask]
            vals.append(np.corrcoef(x, y)[0, 1])
    return float(np.mean(vals))


print('不同类型打分矩阵的平均相关系数：标准版 = %.4f，Efficient 版 = %.4f'
      % (mean_corr(S_std), mean_corr(S_eff)))
print('单个非实体 token-pair 的平均打分：标准版 = %.4f，Efficient 版 = %.4f'
      % (np.mean([m[mask].mean() for m in S_std]),
         np.mean([m[mask].mean() for m in S_eff])))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(Ks, std_params, 'o-', label='标准 GlobalPointer：2DdK')
ax[0].plot(Ks, eff_params, 's-', label='Efficient：2Dd + 4dK')
ax[0].plot(Ks, crf_params, '^-', label='CRF+BIO：2DK')
ax[0].set_yscale('log')
ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v, p: '%.0e' % v))
ax[0].set_xscale('log')
ax[0].set_xlabel('实体类型数 K')
ax[0].set_ylabel('参数量（对数）')
ax[0].set_title('参数量随类型数增长')
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

ax[1].bar(['标准 GlobalPointer', 'Efficient GlobalPointer'],
          [mean_corr(S_std), mean_corr(S_eff)], color=['tab:gray', 'tab:green'],
          width=0.5)
ax[1].axhline(0, color='k', lw=0.8)
ax[1].set_ylabel('不同类型打分矩阵的相关系数')
ax[1].set_title('Efficient 版让“抽取”成为共享成分')
ax[1].set_ylim(0, 1.0)
for x, v in zip([0, 1], [mean_corr(S_std), mean_corr(S_eff)]):
    ax[1].text(x, v + 0.02, '%.3f' % v, ha='center', fontsize=10)
ax[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_04_21_efficient_gp.png', dpi=130)
print('已保存 fig_04_21_efficient_gp.png')
