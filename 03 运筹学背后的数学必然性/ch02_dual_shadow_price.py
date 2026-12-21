import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

from scipy.optimize import linprog

c = np.array([-3.0, -5.0])
A_ub = np.array([[1.0, 2.0], [3.0, 2.0], [1.0, 0.0], [0.0, 1.0]])
b_ub = np.array([14.0, 24.0, 7.0, 6.0])

res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method='highs')
print(f"原问题最优解 = {res.x}")
print(f"原问题最优目标 = {-res.fun}")

b_range = np.linspace(13, 15, 20)
obj_values = []
for b in b_range:
    b_ub_local = b_ub.copy()
    b_ub_local[0] = b
    res_local = linprog(c, A_ub=A_ub, b_ub=b_ub_local, bounds=(0, None), method='highs')
    obj_values.append(-res_local.fun)

shadow_price = np.diff(obj_values).mean() / np.diff(b_range).mean()
print(f"影子价格（资源1）= {shadow_price:.4f}")

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(b_range, obj_values, 'b-o', lw=2, label='最优目标值随资源1变化')
ax.axvline(14.0, color='crimson', ls='--', label='原始资源边界')
ax.set_title('影子价格：最优目标对资源边界的灵敏度', fontsize=14)
ax.set_xlabel('资源1约束边界 b1', fontsize=12)
ax.set_ylabel('最优目标值', fontsize=12)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_03_02_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_03_02_01.png")