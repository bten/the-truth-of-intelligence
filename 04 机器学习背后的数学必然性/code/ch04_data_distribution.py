import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

mu, sigma = 0, 1
data = np.random.normal(mu, sigma, 1000)

count, bins, ignored = plt.hist(data, 30, density=True, alpha=0.6, color='g')
plt.plot(bins, 1/(sigma * np.sqrt(2 * np.pi)) * np.exp( - (bins - mu)**2 / (2 * sigma**2) ), linewidth=2, color='r')
plt.title('数据分布：正态分布示例')
plt.xlabel('值')
plt.ylabel('概率密度')
plt.savefig('fig_04_04_01.png', dpi=150, bbox_inches='tight')
print('图片已保存：fig_04_04_01.png')