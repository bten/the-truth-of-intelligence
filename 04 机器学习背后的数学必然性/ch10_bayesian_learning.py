import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import beta

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

a, b = 1, 1
observations = [1, 0, 1, 1, 1]

x = np.linspace(0, 1, 100)
fig, ax = plt.subplots(figsize=(10, 6))

prior = beta.pdf(x, a, b)
ax.plot(x, prior, 'b-', lw=2, label=f'先验 Beta({a},{b})')

for i, y in enumerate(observations):
    a += y
    b += 1 - y
    posterior = beta.pdf(x, a, b)
    ax.plot(x, posterior, lw=2, label=f'观测{i+1}次后后验 Beta({a},{b})')

ax.set_title('贝叶斯学习：后验分布随观测数据更新', fontsize=14)
ax.set_xlabel('概率 p', fontsize=12)
ax.set_ylabel('概率密度', fontsize=12)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_04_10_01.png', dpi=150)
plt.close()

print('后验 Beta 参数:', a, b, '后验均值:', a/(a+b))
print("\n图片已保存：fig_04_10_01.png")