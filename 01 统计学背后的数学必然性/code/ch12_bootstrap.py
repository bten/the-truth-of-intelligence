import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def compute_gini(wealth_array):
    sorted_w = np.sort(wealth_array)
    n = len(wealth_array)
    cum_w = np.cumsum(sorted_w)
    return (n + 1 - 2 * np.sum(cum_w) / cum_w[-1]) / n

np.random.seed(2026)
N_pop = 300
wealth_sample = np.random.pareto(a=1.8, size=N_pop) * 10000 + 5000

base_gini = compute_gini(wealth_sample)
print(f"当前手握仅有的 300 人现世样本，计算出的点估计基尼系数为: {base_gini:.4f}")

B_bootstraps = 10000
boot_ginis = np.zeros(B_bootstraps)

for b in range(B_bootstraps):
    boot_sample = np.random.choice(wealth_sample, size=N_pop, replace=True)
    boot_ginis[b] = compute_gini(boot_sample)

se_gini = np.std(boot_ginis, ddof=1)
ci_lower = np.percentile(boot_ginis, 2.5)
ci_upper = np.percentile(boot_ginis, 97.5)

print(f"\n=== Bootstrap 计算机暴力突破复杂推断统计量 ===")
print(f"非参数自助测度基尼系数真实标准误 SE = {se_gini:.4f}")
print(f"非参数百分位 95% 真实置信区间 = [{ci_lower:.4f}, {ci_upper:.4f}]")

fig, ax = plt.subplots(figsize=(9.5, 5))
ax.hist(boot_ginis, bins=80, density=True, color='mediumseagreen', alpha=0.7, edgecolor='black', 
        label='10000 个虚拟重抽样平行宇宙的基尼分布')
ax.axvline(base_gini, color='b', ls='-', lw=3, label=f'样本点估计基尼系数 = {base_gini:.4f}')
ax.axvline(ci_lower, color='r', ls='--', lw=2.5, label=f'95% 下界 = {ci_lower:.4f}')
ax.axvline(ci_upper, color='r', ls='--', lw=2.5, label=f'95% 上界 = {ci_upper:.4f}')

ax.set_title('彻底超越任何正态/底库假定！Bootstrap 完美破译非线性复杂指标抽样推断', fontsize=12)
ax.set_xlabel('财富不平等基尼系数', fontsize=11)
ax.set_ylabel('自助重抽样概率密度', fontsize=11)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_01_12_01.png', dpi=150, bbox_inches='tight')
plt.show()

print("图片已保存: fig_01_12_01.png")
