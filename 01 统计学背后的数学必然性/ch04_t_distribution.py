import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t, norm

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

x = np.linspace(-5, 5, 200)

for df in [3, 10, 30, 100]:
    axes[0].plot(x, t.pdf(x, df), label=f't分布(df={df})')
axes[0].plot(x, norm.pdf(x), 'k--', linewidth=2, label='正态分布')
axes[0].set_xlabel('x')
axes[0].set_ylabel('概率密度')
axes[0].set_title('t分布与正态分布的对比')
axes[0].legend()
axes[0].grid(True)

n_simulations = 10000
sample_sizes = [5, 10, 30, 100]
t_statistics = {n: [] for n in sample_sizes}

for _ in range(n_simulations):
    for n in sample_sizes:
        sample = np.random.normal(0, 1, n)
        t_stat = np.mean(sample) / (np.std(sample, ddof=1) / np.sqrt(n))
        t_statistics[n].append(t_stat)

for n in sample_sizes:
    axes[1].hist(t_statistics[n], bins=50, alpha=0.5, density=True, label=f'n={n}')
axes[1].plot(x, norm.pdf(x), 'k--', linewidth=2, label='正态分布')
axes[1].set_xlabel('t统计量')
axes[1].set_ylabel('密度')
axes[1].set_title('不同样本量下t统计量的分布')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig('fig_01_04_01.png', dpi=150, bbox_inches='tight')
plt.show()

print("图片已保存: fig_01_04_01.png")