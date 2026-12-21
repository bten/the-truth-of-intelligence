import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

from sklearn.datasets import make_blobs
X, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=0)

gmm = GaussianMixture(n_components=3, random_state=0).fit(X)
labels = gmm.predict(X)

plt.figure(figsize=(8,6))
plt.scatter(X[:,0], X[:,1], c=labels, cmap='coolwarm')
plt.scatter(gmm.means_[:,0], gmm.means_[:,1], s=200, marker='X', c='black', label='聚类中心')
plt.title('EM算法：高斯混合模型聚类')
plt.xlabel('特征1')
plt.ylabel('特征2')
plt.legend()
plt.savefig('fig_04_12_01.png', dpi=150, bbox_inches='tight')
print('图片已保存：fig_04_12_01.png')