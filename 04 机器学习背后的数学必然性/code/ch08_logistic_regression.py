import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

x = np.linspace(-6, 6, 100)
z = x
p = sigmoid(z)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

ax1.plot(x, p, 'b-', lw=3)
ax1.axhline(0.5, color='r', ls='--', lw=1.5)
ax1.axvline(0, color='r', ls='--', lw=1.5)
ax1.set_title('Sigmoid函数：将任意实数映射到[0,1]', fontsize=14)
ax1.set_xlabel('线性分数 z = w^T x', fontsize=12)
ax1.set_ylabel('概率 P(y=1|x)', fontsize=12)
ax1.grid(True, alpha=0.3)

np.random.seed(42)
n_samples = 100
X = np.random.randn(n_samples, 2)
y = (X[:,0] + X[:,1] > 0).astype(int)

from sklearn.linear_model import LogisticRegression
clf = LogisticRegression(random_state=0).fit(X, y)
w = clf.coef_[0]
b = clf.intercept_[0]

x1 = np.linspace(-3, 3, 100)
x2_boundary = (-w[0]*x1 - b) / w[1]

ax2.scatter(X[y==0][:,0], X[y==0][:,1], c='red', label='类别0')
ax2.scatter(X[y==1][:,0], X[y==1][:,1], c='blue', label='类别1')
ax2.plot(x1, x2_boundary, 'k-', lw=2, label='决策边界')
ax2.set_title('逻辑回归：找到概率为0.5的决策边界', fontsize=14)
ax2.set_xlabel('特征1', fontsize=12)
ax2.set_ylabel('特征2', fontsize=12)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_04_08_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_04_08_01.png")