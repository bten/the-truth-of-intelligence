import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)

def objective(x):
    return x[0]**2 + x[1]**2

def gradient(x):
    return np.array([2*x[0], 2*x[1]])

def constraint_g1(x):
    return x[0] + x[1] - 2

def grad_g1(x):
    return np.array([1.0, 1.0])

x_opt = np.array([1.0, 1.0])
grad_f = gradient(x_opt)
grad_g = grad_g1(x_opt)

lambda_kkt = grad_f[0] / grad_g[0]

print("=== KKT 条件验证 ===")
print(f"最优解 x* = {x_opt}")
print(f"目标函数梯度 ∇f(x*) = {grad_f}")
print(f"约束函数梯度 ∇g1(x*) = {grad_g}")
print(f"拉格朗日乘数 λ* = {lambda_kkt}")
print(f"KKT 条件检查：∇f + λ∇g = {grad_f + lambda_kkt * grad_g}")
print(f"约束可行性：g1(x*) = {constraint_g1(x_opt)}")
print(f"互补松弛：λ * g1(x*) = {lambda_kkt * constraint_g1(x_opt)}")

fig, ax = plt.subplots(figsize=(10, 6))
x1 = np.linspace(-1, 3, 100)
x2 = np.linspace(-1, 3, 100)
X1, X2 = np.meshgrid(x1, x2)
Z = X1**2 + X2**2

contour = ax.contour(X1, X2, Z, levels=20, cmap='Blues')
ax.clabel(contour, inline=True, fontsize=8)

ax.plot(x1, 2 - x1, 'r-', lw=2, label='约束边界 g1(x)=0')
ax.quiver(x_opt[0], x_opt[1], grad_f[0], grad_f[1], color='crimson', 
          label='目标梯度 ∇f', scale=15)
ax.quiver(x_opt[0], x_opt[1], lambda_kkt*grad_g[0], lambda_kkt*grad_g[1], 
          color='mediumseagreen', label='λ∇g', scale=15)

ax.plot(x_opt[0], x_opt[1], 'm*', markersize=15, label='KKT 最优解')

ax.set_title('KKT 条件几何验证：目标梯度与约束梯度反向平衡', fontsize=14)
ax.set_xlabel('x1', fontsize=12)
ax.set_ylabel('x2', fontsize=12)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('fig_03_03_01.png', dpi=150)
plt.close()

print("\n图片已保存：fig_03_03_01.png")