import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import NMF

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

X = np.random.rand(50, 10) * 5

nmf = NMF(n_components=3, init='random', random_state=0)
W = nmf.fit_transform(X)
H = nmf.components_

plt.figure(figsize=(12,6))
plt.subplot(121)
plt.imshow(X, aspect='auto', cmap='viridis')
plt.title('原始矩阵')
plt.xlabel('特征')
plt.ylabel('样本')

plt.subplot(122)
X_reconstructed = W @ H
plt.imshow(X_reconstructed, aspect='auto', cmap='viridis')
plt.title('矩阵分解重构')
plt.xlabel('特征')
plt.ylabel('样本')
plt.savefig('fig_04_18_01.png', dpi=150, bbox_inches='tight')
print('图片已保存：fig_04_18_01.png')