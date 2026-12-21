import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

from sklearn.datasets import make_circles
X, y = make_circles(n_samples=200, noise=0.1, random_state=0)

fig, axes = plt.subplots(1, 3, figsize=(15,5))
for i, n_estimators in enumerate([1, 10, 50]):
    model = GradientBoostingClassifier(n_estimators=n_estimators, random_state=0).fit(X, y)
    x_min, x_max = X[:,0].min()-0.5, X[:,0].max()+0.5
    y_min, y_max = X[:,1].min()-0.5, X[:,1].max()+0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02), np.arange(y_min, y_max, 0.02))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    axes[i].contourf(xx, yy, Z, alpha=0.4, cmap='coolwarm')
    axes[i].scatter(X[:,0], X[:,1], c=y, cmap='coolwarm')
    axes[i].set_title(f'梯度提升（树数量={n_estimators}）')
    axes[i].set_xlabel('x1')
    axes[i].set_ylabel('x2')
plt.savefig('fig_04_15_01.png', dpi=150, bbox_inches='tight')
print('图片已保存：fig_04_15_01.png')