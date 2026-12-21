import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

phases = ['问题定义', '数据收集', '特征工程', '模型训练', '评估', '部署', '监控']
days = [5, 15, 20, 10, 5, 5, 20]

plt.figure(figsize=(10,6))
plt.bar(phases, days, color=['blue', 'green', 'orange', 'red', 'purple', 'brown', 'pink'])
plt.title('机器学习项目各阶段耗时')
plt.xlabel('阶段')
plt.ylabel('天数')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('fig_04_25_01.png', dpi=150, bbox_inches='tight')
print('图片已保存：fig_04_25_01.png')