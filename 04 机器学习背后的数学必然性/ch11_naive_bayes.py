import numpy as np
import matplotlib.pyplot as plt
from sklearn.naive_bayes import MultinomialNB

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

X = [[2, 1, 0], [0, 1, 3], [3, 1, 0], [0, 0, 2]]
y = [1, 0, 1, 0]
clf = MultinomialNB(alpha=1.0).fit(X, y)
pred = clf.predict([[1, 1, 0], [0, 0, 4]])
print('预测结果:', pred)

fig, ax = plt.subplots(figsize=(10, 6))

feature_names = ['特征1', '特征2', '特征3']
class_0_mean = np.mean(np.array(X)[np.array(y)==0], axis=0)
class_1_mean = np.mean(np.array(X)[np.array(y)==1], axis=0)

x = np.arange(len(feature_names))
width = 0.35

ax.bar(x - width/2, class_0_mean, width, label='类别0均值')
ax.bar(x + width/2, class_1_mean, width, label='类别1均值')

ax.set_title('朴素贝叶斯：特征条件独立假设下的类别特征分布', fontsize=14)
ax.set_xlabel('特征', fontsize=12)
ax.set_ylabel('特征值均值', fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(feature_names)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_04_11_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_04_11_01.png")