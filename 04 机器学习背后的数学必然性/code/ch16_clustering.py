import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

from sklearn.datasets import make_blobs
X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.8, random_state=0)

fig, axes = plt.subplots(1, 2, figsize=(12,5))
axes[0].scatter(X[:,0], X[:,1])
axes[0].set_title('原始数据')
axes[0].set_xlabel('特征1')
axes[0].set_ylabel('特征2')

kmeans = KMeans(n_clusters=4, random_state=0).fit(X)
labels = kmeans.labels_
axes[1].scatter(X[:,0], X[:,1], c=labels, cmap='coolwarm')
axes[1].scatter(kmeans.cluster_centers_[:,0], kmeans.cluster_centers_[:,1], s=200, marker='X', c='black')
axes[1].set_title('K-Means聚类结果')
axes[1].set_xlabel('特征1')
axes[1].set_ylabel('特征2')
plt.savefig('fig_04_16_01.png', dpi=150, bbox_inches='tight')
print('图片已保存：fig_04_16_01.png')