import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(2026)
true_mu, true_sigma = 5.0, 2.0
N = 5000

samples = np.random.normal(true_mu, true_sigma, N)

T1 = np.sum(samples)
T2 = np.sum(samples**2)

print(f"原始数据量：{N} 个浮点数")
print(f"压铸提取的充分统计量 T1 (求和) = {T1:.2f}, T2 (平方和) = {T2:.2f}")

def log_likelihood_full(mu, sigma2, data):
    n = len(data)
    return -0.5 * n * np.log(2 * np.pi * sigma2) - (1.0 / (2 * sigma2)) * np.sum((data - mu)**2)

def log_likelihood_sufficient(mu, sigma2, t1, t2, n):
    return -0.5 * n * np.log(2 * np.pi * sigma2) - (1.0 / (2 * sigma2)) * (t2 - 2 * mu * t1 + n * mu**2)

mu_grid = np.linspace(4.5, 5.5, 100)
ll_full_list = [log_likelihood_full(m, true_sigma**2, samples) for m in mu_grid]
ll_suff_list = [log_likelihood_sufficient(m, true_sigma**2, T1, T2, N) for m in mu_grid]

diff = np.max(np.abs(np.array(ll_full_list) - np.array(ll_suff_list)))
print(f"两套计算方法在整个网格上的最大对数似然偏差为: {diff:.1e}")

plt.figure(figsize=(9, 5))
plt.plot(mu_grid, ll_full_list, 'b-', lw=3, label='使用 5000 条全样本数据计算似然')
plt.plot(mu_grid, ll_suff_list, 'r--', lw=2, label='仅依靠 2 个充分统计量 (T1, T2) 计算似然')
plt.axvline(np.mean(samples), color='g', ls=':', label=f'样本解析 MLE 极值点 ({np.mean(samples):.3f})')
plt.title('全量原始样本 vs 充分统计量浓缩的对数似然曲面完美重合', fontsize=13)
plt.xlabel(r'候选均值参数 $\mu$', fontsize=11)
plt.ylabel('对数似然 Log-Likelihood', fontsize=11)
plt.legend(loc='lower center')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig_01_02_01.png', dpi=150, bbox_inches='tight')
plt.show()

print("图片已保存: fig_01_02_01.png")
