import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
rng = np.random.default_rng(2026)
n_pairs = 15000
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for d in [2, 10, 100, 1000, 4096]:
    # 由旋转对称性，内积与一个均匀球面向量的第一坐标同分布。
    z = rng.standard_normal(n_pairs)
    cosine = z / np.sqrt(z*z + rng.chisquare(d-1, n_pairs))
    angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    print(d, cosine.var(), np.mean(abs(angle-90) <= 1))
    assert abs(d*cosine.var()-1) < 0.07
    ax = axes[0 if d <= 100 else 1]
    bins = np.linspace(0, 180, 121) if d <= 100 else np.linspace(80, 100, 101)
    ax.hist(angle, bins=bins, weights=np.full(n_pairs, 1/(n_pairs*np.diff(bins)[0])),
            histtype='step', lw=2, label=f'd = {d}')
for ax in axes:
    ax.axvline(90, ls='--', color='gray')
    ax.set(xlabel='夹角（度）', ylabel='概率密度（每度）')
    ax.legend()
axes[0].set_title('完整角度范围')
axes[1].set_title('高维样本局部放大（80° 至 100°）')
fig.tight_layout()
plt.savefig('fig_00_09_01.png', dpi=150)
plt.show()