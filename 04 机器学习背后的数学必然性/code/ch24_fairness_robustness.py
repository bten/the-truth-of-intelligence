import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

np.random.seed(0)
group_a = np.random.randn(50, 2) + np.array([0, 0])
group_b = np.random.randn(50, 2) + np.array([1, 1])
X = np.vstack([group_a, group_b])
y = np.array([0]*50 + [1]*50)

plt.figure(figsize=(8,6))
plt.scatter(group_a[:,0], group_a[:,1], c='blue', label='群体A')
plt.scatter(group_b[:,0], group_b[:,1], c='red', label='群体B')
plt.title('数据分布与公平性')
plt.xlabel('特征1')
plt.ylabel('特征2')
plt.legend()
plt.savefig('fig_04_24_01.png', dpi=150, bbox_inches='tight')
print('图片已保存：fig_04_24_01.png')