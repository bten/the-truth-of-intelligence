import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

costs = np.array([
    [82, 83, 69, 92],
    [77, 37, 49, 92],
    [11, 69,  5, 86],
    [ 8,  9, 98, 23]
], dtype=float)

num_workers, num_tasks = costs.shape
num_vars = num_workers * num_tasks

A_tu = np.zeros((num_workers + num_tasks, num_vars))
for i in range(num_workers):
    A_tu[i, i*num_tasks : (i+1)*num_tasks] = 1.0
for j in range(num_tasks):
    A_tu[num_workers + j, j::num_tasks] = 1.0
b_rhs = np.ones(num_workers + num_tasks)

from scipy.optimize import linprog
res_continuous = linprog(costs.ravel(), A_eq=A_tu[:-1], b_eq=b_rhs[:-1], bounds=(0.0, 1.0), method='highs')

sol_matrix = res_continuous.x.reshape(num_workers, num_tasks)
print("=== 连续线性规划全模幺整数自动兑现实证 ===")
print("仅仅执行纯实数连续 LP 求解，打印最终分配矩阵变量值：")
print(np.round(sol_matrix, 4))
print(f"\n检查最大离散小数残差: {np.max(np.abs(sol_matrix - np.round(sol_matrix))):.1e}")
print("完全没有非整数余数！0 与 1 绝对精准切落网格点，组合爆炸被完全降维消解！")

fig, ax = plt.subplots(figsize=(8, 6))
cax = ax.matshow(sol_matrix, cmap='Blues', vmin=0, vmax=1)
for i in range(num_workers):
    for j in range(num_tasks):
        ax.text(j, i, f"x={sol_matrix[i,j]:.0f}\n(Cost:{costs[i,j]:.0f})", ha='center', va='center', fontsize=12,
                color='white' if sol_matrix[i,j]>0.5 else 'black', fontweight='bold')
ax.set_xticks(range(num_tasks)); ax.set_xticklabels([f"任务 #{j+1}" for j in range(num_tasks)])
ax.set_yticks(range(num_workers)); ax.set_yticklabels([f"工人 #{i+1}" for i in range(num_workers)])
ax.set_title('霍夫曼-克鲁斯卡尔全模幺奇迹：连续松弛自发解出 0-1 完美整分配', fontsize=13)
plt.tight_layout()
plt.savefig('fig_03_06_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_03_06_01.png")