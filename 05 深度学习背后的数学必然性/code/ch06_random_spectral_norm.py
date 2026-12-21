"""
随机矩阵的谱范数的快速估计
参考：苏剑林《随机矩阵的谱范数的快速估计》
      https://spaces.ac.cn/archives/11335

结论：
  设 W ∈ R^{n×m}，元素独立服从 N(0,1)，则
      E[||W||_2]      ≈ sqrt(n) + sqrt(m)
      E[sigma_min(W)] ≈ sqrt(n) - sqrt(m)      (n >= m)
  其中 sigma_min 指从大到小第 m 个奇异值。

推导要点：
      ||W||_2 = max_{||u||=||v||=1} u^T W v
            ≈ max_{||u||=1} u^T W v + max_{||v||=1} u^T W v
            = ||W v|| + ||u^T W||,
  再对两边取期望并利用 E||W v||^2 = n, E||u^T W||^2 = m。

运行：python ch06_random_spectral_norm.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

RNG = np.random.default_rng(2025)
SHAPES = [(100, 50), (200, 100), (400, 200), (600, 300), (800, 400)]
TRIALS = 300

records = []
for n, m in SHAPES:
    norms, mins = [], []
    for _ in range(TRIALS):
        W = RNG.standard_normal((n, m))
        s = np.linalg.svd(W, compute_uv=False)
        norms.append(s[0])
        mins.append(s[-1])
    norms = np.array(norms)
    mins = np.array(mins)
    rec = dict(
        n=n, m=m,
        norm_mean=norms.mean(), norm_std=norms.std(),
        norm_theory=np.sqrt(n) + np.sqrt(m),
        min_mean=mins.mean(), min_theory=np.sqrt(n) - np.sqrt(m),
    )
    records.append(rec)
    print(f"形状 {n:4d}x{m:<4d} | 最大奇异值 实测 {rec['norm_mean']:.4f} "
          f"± {rec['norm_std']:.4f}, 理论 {rec['norm_theory']:.4f} | "
          f"最小奇异值 实测 {rec['min_mean']:.4f}, 理论 {rec['min_theory']:.4f}")

rel = [abs(r['norm_mean'] - r['norm_theory']) / r['norm_theory'] for r in records]
print(f"\n谱范数估计的最大相对误差：{max(rel):.4%}")

# 检验“两个半成品”的期望：随机单位向量下 E||W v||≈√n，E||u^T W||≈√m
n, m = 400, 200
W = RNG.standard_normal((n, m))
rand_norm_v, rand_norm_u = [], []
for _ in range(2000):
    v = RNG.standard_normal(m); v /= np.linalg.norm(v)
    u = RNG.standard_normal(n); u /= np.linalg.norm(u)
    rand_norm_v.append(np.linalg.norm(W @ v))
    rand_norm_u.append(np.linalg.norm(u @ W))
rand_norm_v, rand_norm_u = np.array(rand_norm_v), np.array(rand_norm_u)
print(f"\n随机单位向量：E||W v||={rand_norm_v.mean():.4f}（理论 √n={np.sqrt(n):.4f}），"
      f"E||u^T W||={rand_norm_u.mean():.4f}（理论 √m={np.sqrt(m):.4f}），"
      f"两者之和 {rand_norm_v.mean() + rand_norm_u.mean():.4f}"
      f"（谱范数实测 {np.linalg.svd(W, compute_uv=False)[0]:.4f}）")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
x = np.arange(len(records))
labels = [f"{r['n']}×{r['m']}" for r in records]
ax.plot(x, [r['norm_theory'] for r in records], 'o-', label=r'理论 $\sqrt{n}+\sqrt{m}$')
ax.plot(x, [r['norm_mean'] for r in records], 's--', label='实测均值')
ax.fill_between(x,
                [r['norm_mean'] - r['norm_std'] for r in records],
                [r['norm_mean'] + r['norm_std'] for r in records],
                alpha=0.18, label='实测 ±1 标准差')
ax.plot(x, [r['min_theory'] for r in records], '^-', color='tab:green', label=r'下界 $\sqrt{n}-\sqrt{m}$')
ax.plot(x, [r['min_mean'] for r in records], 'v--', color='tab:red', label='最小奇异值实测')
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=20)
ax.set_ylabel('奇异值')
ax.set_title('随机正态矩阵：谱范数与最小奇异值')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
ax.bar(x - 0.18, [abs(r['norm_mean'] - r['norm_theory']) / r['norm_theory'] for r in records],
       width=0.36, label='谱范数相对误差')
ax.bar(x + 0.18, [abs(r['min_mean'] - r['min_theory']) / max(r['min_theory'], 1e-9) for r in records],
       width=0.36, label='最小奇异值相对误差')
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=20)
ax.set_ylabel('相对误差')
ax.set_title('近似精度随矩阵尺寸的变化')
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_05_06_random_spectral_norm.png', dpi=150)
print('\n图已保存：fig_05_06_random_spectral_norm.png')
