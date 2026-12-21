import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)

true_mean = 50
true_std = 10
n_samples = 20
n_experiments = 10000

confidence_level = 0.95
z = t.ppf(1 - (1 - confidence_level) / 2, df=n_samples - 1)

coverage_count = 0
intervals = []

for _ in range(n_experiments):
    sample = np.random.normal(true_mean, true_std, n_samples)
    sample_mean = np.mean(sample)
    sample_std = np.std(sample, ddof=1)
    margin_of_error = z * sample_std / np.sqrt(n_samples)
    lower = sample_mean - margin_of_error
    upper = sample_mean + margin_of_error
    intervals.append((lower, upper))
    if lower <= true_mean <= upper:
        coverage_count += 1

coverage_rate = coverage_count / n_experiments
print(f"理论覆盖率: {confidence_level*100}%")
print(f"实际覆盖率: {coverage_rate*100:.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

n_display = 50
colors = ['green' if lower <= true_mean <= upper else 'red' 
          for lower, upper in intervals[:n_display]]
for i, (lower, upper) in enumerate(intervals[:n_display]):
    axes[0].plot([lower, upper], [i, i], color=colors[i], linewidth=2)
axes[0].axvline(true_mean, color='black', linestyle='--', linewidth=2, label=f'真实均值={true_mean}')
axes[0].set_xlabel('置信区间')
axes[0].set_ylabel('实验编号')
axes[0].set_title(f'50个置信区间的覆盖情况(理论覆盖率{confidence_level*100}%)')
axes[0].legend()

sample_sizes = [5, 10, 20, 50, 100]
coverages = []
for n in sample_sizes:
    cnt = 0
    for _ in range(1000):
        sample = np.random.normal(true_mean, true_std, n)
        m = np.mean(sample)
        s = np.std(sample, ddof=1)
        z_t = t.ppf(0.975, df=n-1)
        moe = z_t * s / np.sqrt(n)
        if m - moe <= true_mean <= m + moe:
            cnt += 1
    coverages.append(cnt / 1000)

axes[1].bar(range(len(sample_sizes)), coverages, color='skyblue')
axes[1].axhline(confidence_level, color='red', linestyle='--', label='理论覆盖率')
axes[1].set_xticks(range(len(sample_sizes)))
axes[1].set_xticklabels([str(n) for n in sample_sizes])
axes[1].set_xlabel('样本量')
axes[1].set_ylabel('实际覆盖率')
axes[1].set_title('不同样本量下的置信区间覆盖率')
axes[1].legend()
axes[1].grid(True, axis='y')

plt.tight_layout()
plt.savefig('fig_01_05_01.png', dpi=150, bbox_inches='tight')
plt.show()

print("图片已保存: fig_01_05_01.png")