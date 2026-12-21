import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, cauchy

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)

def clt_demo(distribution, n_samples, n_trials=10000):
    sums = []
    for _ in range(n_trials):
        sample = distribution(size=n_samples)
        sums.append(np.mean(sample))
    return np.array(sums)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

distributions = [
    ('均匀分布', lambda size: np.random.uniform(-1, 1, size)),
    ('泊松分布', lambda size: np.random.poisson(5, size)),
    ('指数分布', lambda size: np.random.exponential(1, size)),
    ('二项分布', lambda size: np.random.binomial(10, 0.5, size)),
    ('柯西分布(重尾)', lambda size: np.random.standard_cauchy(size)),
]

for i, (name, dist_func) in enumerate(distributions):
    row, col = i // 3, i % 3
    ax = axes[row, col]
    
    for n in [10, 50, 200]:
        sums = clt_demo(dist_func, n)
        ax.hist(sums, bins=50, alpha=0.5, density=True, label=f'n={n}')
    
    if '柯西' not in name:
        x = np.linspace(-3, 3, 100)
        ax.plot(x, norm.pdf(x), 'k-', linewidth=2, label='标准正态')
    
    ax.set_title(f'{name}的CLT收敛')
    ax.legend()
    ax.grid(True)

axes[1, 2].axis('off')

plt.tight_layout()
plt.savefig('fig_01_03_01.png', dpi=150, bbox_inches='tight')
plt.show()

print("图片已保存: fig_01_03_01.png")