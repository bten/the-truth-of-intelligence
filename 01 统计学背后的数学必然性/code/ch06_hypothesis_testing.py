import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

x = np.linspace(-4, 4, 200)
mu0, mu1 = 0, 1.5
sigma = 1

axes[0].plot(x, norm.pdf(x, mu0, sigma), 'b-', label='H0: μ=0')
axes[0].plot(x, norm.pdf(x, mu1, sigma), 'r-', label='H1: μ=1.5')

alpha = 0.05
critical_value = norm.ppf(1 - alpha, mu0, sigma)
axes[0].axvline(critical_value, color='k', linestyle='--', label=f'临界值={critical_value:.2f}')

x_shade = np.linspace(critical_value, 4, 100)
axes[0].fill_between(x_shade, norm.pdf(x_shade, mu0, sigma), alpha=0.3, color='blue', label='第一类错误(α)')
axes[0].fill_between(x_shade, norm.pdf(x_shade, mu1, sigma), alpha=0.3, color='red', label='检验功效(1-β)')

axes[0].set_xlabel('检验统计量')
axes[0].set_ylabel('概率密度')
axes[0].set_title('假设检验的两类错误与检验功效')
axes[0].legend()
axes[0].grid(True)

n_experiments = 10000
n_tests = 20
alpha = 0.05

p_values_all = []
for _ in range(n_experiments):
    p_values = []
    for _ in range(n_tests):
        sample = np.random.normal(0, 1, 30)
        z_stat = np.mean(sample) / (1 / np.sqrt(30))
        p_value = 2 * (1 - norm.cdf(np.abs(z_stat)))
        p_values.append(p_value)
    p_values_all.append(p_values)

fwer = np.mean([any(p < alpha for p in ps) for ps in p_values_all])
print(f"FWER(多重检验时的家族误差率): {fwer*100:.2f}%")
print(f"单次检验的α: {alpha*100}%")

p_flat = np.array(p_values_all).flatten()
axes[1].hist(p_flat, bins=20, density=True, edgecolor='black')
axes[1].axhline(1, color='red', linestyle='--', label='均匀分布(原假设为真)')
axes[1].set_xlabel('p值')
axes[1].set_ylabel('密度')
axes[1].set_title('多重检验时的p值分布(原假设为真)')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig('fig_01_06_01.png', dpi=150, bbox_inches='tight')
plt.show()

print("图片已保存: fig_01_06_01.png")