import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

from sklearn.datasets import make_blobs
X, y = make_blobs(n_samples=100, centers=3, n_features=4, random_state=0)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0], X_pca[:,1], c=y, cmap='coolwarm')
plt.title('PCA降维：4维→2维')
plt.xlabel(f'主成分1（方差解释率={pca.explained_variance_ratio_[0]:.2f}）')
plt.ylabel(f'主成分2（方差解释率={pca.explained_variance_ratio_[1]:.2f}）')
plt.savefig('fig_04_17_01.png', dpi=150, bbox_inches='tight')
print('图片已保存：fig_04_17_01.png')