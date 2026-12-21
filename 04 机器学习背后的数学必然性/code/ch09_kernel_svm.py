import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

from sklearn.datasets import make_circles
X, y = make_circles(n_samples=100, noise=0.1, random_state=0)

fig, axes = plt.subplots(1, 2, figsize=(12,5))
axes[0].scatter(X[:,0], X[:,1], c=y, cmap='coolwarm')
axes[0].set_title('原始数据：线性不可分')
axes[0].set_xlabel('x1')
axes[0].set_ylabel('x2')

model = SVC(kernel='rbf', gamma='scale').fit(X, y)
x_min, x_max = X[:,0].min()-0.5, X[:,0].max()+0.5
y_min, y_max = X[:,1].min()-0.5, X[:,1].max()+0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02), np.arange(y_min, y_max, 0.02))
Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
axes[1].contourf(xx, yy, Z, alpha=0.4, cmap='coolwarm')
axes[1].scatter(X[:,0], X[:,1], c=y, cmap='coolwarm')
axes[1].set_title('核SVM：非线性可分')
axes[1].set_xlabel('x1')
axes[1].set_ylabel('x2')
plt.savefig('fig_04_09_01.png', dpi=150, bbox_inches='tight')
print('图片已保存：fig_04_09_01.png')