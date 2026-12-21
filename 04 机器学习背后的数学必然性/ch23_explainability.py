import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

np.random.seed(0)
X = np.random.randn(100, 3)
y = 2*X[:,0] + 1*X[:,1] + 0.5*X[:,2] + np.random.randn(100)*0.1

model = LinearRegression().fit(X, y)
coefficients = model.coef_
features = ['特征1', '特征2', '特征3']

plt.figure(figsize=(8,6))
plt.bar(features, coefficients, color=['blue', 'green', 'orange'])
plt.title('线性模型权重解释')
plt.xlabel('特征')
plt.ylabel('权重')
plt.savefig('fig_04_23_01.png', dpi=150, bbox_inches='tight')
print('图片已保存：fig_04_23_01.png')