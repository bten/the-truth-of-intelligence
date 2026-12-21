import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

rng = np.random.default_rng(0)
X = rng.uniform(-2, 2, size=(400, 2))
y = ((X[:,0]**2 + X[:,1]**2) < 1.2).astype(int)

rule_pred = (X[:,0] + X[:,1] > 0).astype(int)
model = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, y)
learned_pred = model.predict(X)

rule_acc = accuracy_score(y, rule_pred)
learned_acc = accuracy_score(y, learned_pred)

print('手写规则准确率:', rule_acc)
print('学习模型准确率:', learned_acc)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

x1 = np.linspace(-2, 2, 100)
x2 = np.linspace(-2, 2, 100)
X1, X2 = np.meshgrid(x1, x2)
Z = ((X1**2 + X2**2) < 1.2).astype(int)

ax1.contourf(X1, X2, Z, cmap='Blues', alpha=0.3)
ax1.scatter(X[y==0][:,0], X[y==0][:,1], c='red', label='类别0')
ax1.scatter(X[y==1][:,0], X[y==1][:,1], c='blue', label='类别1')
ax1.plot(x1, -x1, 'k--', lw=2, label='线性规则边界')
ax1.set_title('手写线性规则 vs 真实圆形边界', fontsize=14)
ax1.set_xlabel('特征1', fontsize=12)
ax1.set_ylabel('特征2', fontsize=12)
ax1.legend()
ax1.grid(True, alpha=0.3)

Z_pred = model.predict(np.c_[X1.ravel(), X2.ravel()]).reshape(X1.shape)
ax2.contourf(X1, X2, Z_pred, cmap='Blues', alpha=0.3)
ax2.scatter(X[y==0][:,0], X[y==0][:,1], c='red', label='类别0')
ax2.scatter(X[y==1][:,0], X[y==1][:,1], c='blue', label='类别1')
ax2.set_title(f'决策树学习模型 (准确率={learned_acc:.2f})', fontsize=14)
ax2.set_xlabel('特征1', fontsize=12)
ax2.set_ylabel('特征2', fontsize=12)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_04_01_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_04_01_01.png")