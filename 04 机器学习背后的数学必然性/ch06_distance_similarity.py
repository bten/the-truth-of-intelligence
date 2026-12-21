import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

from sklearn.datasets import make_blobs
X, y = make_blobs(n_samples=100, centers=3, n_features=2, random_state=0)

plt.figure(figsize=(10,5))
plt.subplot(121)
plt.scatter(X[:,0], X[:,1], c=y, cmap='coolwarm')
plt.title('原始空间')
plt.xlabel('特征1')
plt.ylabel('特征2')

from sklearn.preprocessing import StandardScaler
X_scaled = StandardScaler().fit_transform(X)
plt.subplot(122)
plt.scatter(X_scaled[:,0], X_scaled[:,1], c=y, cmap='coolwarm')
plt.title('标准化后空间')
plt.xlabel('标准化特征1')
plt.ylabel('标准化特征2')
plt.savefig('fig_04_06_01.png', dpi=150, bbox_inches='tight')
print('图片已保存：fig_04_06_01.png')