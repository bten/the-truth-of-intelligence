import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

np.random.seed(0)
X = np.random.randn(100, 2)
y = (X[:,0]**2 + X[:,1]**2 < 1).astype(int)

plt.figure(figsize=(10,5))
plt.subplot(121)
plt.scatter(X[:,0], X[:,1], c=y, cmap='coolwarm')
plt.title('原始特征空间')
plt.xlabel('x1')
plt.ylabel('x2')

X_transformed = np.column_stack([X[:,0]**2, X[:,1]**2])
plt.subplot(122)
plt.scatter(X_transformed[:,0], X_transformed[:,1], c=y, cmap='coolwarm')
plt.axhline(y=1, color='r', linestyle='--')
plt.title('特征变换后空间')
plt.xlabel('x1^2')
plt.ylabel('x2^2')
plt.savefig('fig_04_05_01.png', dpi=150, bbox_inches='tight')
print('图片已保存：fig_04_05_01.png')