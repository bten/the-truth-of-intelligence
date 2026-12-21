import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

def dirichlet_function(x):
    if isinstance(x, np.ndarray):
        return np.array([1.0 if (n).is_integer() else 0.0 for n in x])
    return 1.0 if x.is_integer() else 0.0

def riemann_integral(f, a, b, n_samples=1000000):
    x = np.random.uniform(a, b, n_samples)
    return (b - a) * np.mean(f(x))

def lebesgue_integral(f, a, b, n_samples=1000000):
    x = np.random.uniform(a, b, n_samples)
    values = f(x)
    unique_values = np.unique(values)
    integral = 0.0
    for val in unique_values:
        measure = np.mean(values == val)
        integral += val * measure * (b - a)
    return integral

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

x_fine = np.linspace(0, 1, 1000)
y_fine = np.array([dirichlet_function(x) for x in x_fine])

axes[0].plot(x_fine, y_fine, 'b-', linewidth=0.5, alpha=0.5)
axes[0].scatter([0, 0.5, 1], [1, 1, 1], c='red', s=50, zorder=5, label='有理数点(值=1)')
axes[0].set_title('狄利克雷函数：有理数点取1，无理数点取0', fontsize=12)
axes[0].set_xlabel('x')
axes[0].set_ylabel('f(x)')
axes[0].set_ylim(-0.1, 1.1)
axes[0].legend()

n_trials = 10
riemann_results = []
lebesgue_results = []

for _ in range(n_trials):
    riemann_results.append(riemann_integral(dirichlet_function, 0, 1))
    lebesgue_results.append(lebesgue_integral(dirichlet_function, 0, 1))

axes[1].boxplot([riemann_results, lebesgue_results], tick_labels=['黎曼积分(随机采样)', '勒贝格积分'])
axes[1].axhline(y=0, color='r', linestyle='--', linewidth=2, label='真实积分值=0')
axes[1].set_title('积分结果对比', fontsize=12)
axes[1].set_ylabel('积分值')
axes[1].legend()

plt.tight_layout()
plt.savefig('fig_00_05_01.png', dpi=150)
plt.show()

print("勒贝格积分 vs 黎曼积分验证：")
print(f"黎曼积分结果(10次平均): {np.mean(riemann_results):.6f} (方差: {np.var(riemann_results):.10f})")
print(f"勒贝格积分结果(10次平均): {np.mean(lebesgue_results):.6f} (方差: {np.var(lebesgue_results):.10f})")
print(f"真实积分值: 0")
print("\n关键洞察：")
print("- 黎曼积分：按区间切片，对狄利克雷函数几乎每次采样都遇到无理数(值=0)，但偶尔遇到有理数(值=1)导致结果不稳定")
print("- 勒贝格积分：按函数值分类，先统计每个值对应的测度(概率)，再相乘求和")
print("- 由于有理数集合的勒贝格测度为0，所以积分精确等于0！")
print("- 这就是测度论的威力：它能处理传统积分无法处理的病态函数！")