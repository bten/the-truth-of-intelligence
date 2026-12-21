import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import beta, binom

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)

prior_alpha = 1
prior_beta = 1

observations = [1, 5, 10, 20, 50, 100]
successes = [1, 3, 7, 14, 35, 70]

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

x = np.linspace(0, 1, 200)

for i, (n, k) in enumerate(zip(observations, successes)):
    row, col = i // 3, i % 3
    ax = axes[row, col]
    
    post_alpha = prior_alpha + k
    post_beta = prior_beta + (n - k)
    
    ax.plot(x, beta.pdf(x, prior_alpha, prior_beta), 'b-', label='先验分布')
    ax.plot(x, beta.pdf(x, post_alpha, post_beta), 'r-', label='后验分布')
    
    likelihood = binom.pmf(k, n, x)
    likelihood = likelihood / np.max(likelihood) * np.max(beta.pdf(x, post_alpha, post_beta))
    ax.plot(x, likelihood, 'g--', label='似然(归一化)')
    
    ax.set_title(f'观察{n}次,成功{k}次')
    ax.legend()
    ax.grid(True)

plt.tight_layout()
plt.savefig('fig_01_09_01.png', dpi=150, bbox_inches='tight')
plt.show()

print("图片已保存: fig_01_09_01.png")