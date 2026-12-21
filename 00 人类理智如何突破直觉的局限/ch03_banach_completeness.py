import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

def babylonian_sqrt2(n_iterations=20):
    sequence = [1.0]
    for _ in range(n_iterations):
        next_val = 0.5 * (sequence[-1] + 2.0 / sequence[-1])
        sequence.append(next_val)
    return np.array(sequence)

sqrt2_sequence = babylonian_sqrt2()
true_sqrt2 = np.sqrt(2)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(sqrt2_sequence, 'b-o', markersize=6, label='有理数柯西序列')
axes[0].axhline(y=true_sqrt2, color='r', linestyle='--', linewidth=2, label=f'真实极限 $\\sqrt{{2}} \\approx {true_sqrt2:.10f}$')
axes[0].set_title('有理数空间中的柯西序列：极限漏出', fontsize=12)
axes[0].set_xlabel('迭代次数')
axes[0].set_ylabel('序列值')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

errors = np.abs(sqrt2_sequence - true_sqrt2)
axes[1].semilogy(errors, 'g-s', markersize=6)
axes[1].set_title('收敛误差：指数级下降', fontsize=12)
axes[1].set_xlabel('迭代次数')
axes[1].set_ylabel('与 $\\sqrt{2}$ 的绝对误差')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_00_03_01.png', dpi=150)
plt.show()

print("巴拿赫完备性验证：")
print(f"序列最终值: {sqrt2_sequence[-1]}")
print(f"真实极限 $\\sqrt{{2}}$: {true_sqrt2}")
print(f"误差: {errors[-1]}")
print("\n关键洞察：")
print("- 这是一个有理数柯西序列（每一项都是有理数）")
print("- 在有理数空间中：极限 $\\sqrt{2}$ 是无理数，不在空间内 → 不完备！")
print("- 在实数空间中：极限 $\\sqrt{2}$ 在空间内 → 完备！")
print("- 巴拿赫空间就是像实数空间这样，所有柯西序列都能找到归宿的完备空间！")