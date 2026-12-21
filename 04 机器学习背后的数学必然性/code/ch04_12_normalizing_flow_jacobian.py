"""验证 pytorch-normalizing-flows 的核心：雅可比行列式是密度变换的体积代价。

可逆变换 z=f(x) 把基分布 p_Z 推到 x 的分布：
    p_X(x) = p_Z(f(x)) * |det df/dx|
训练流最大化 log p_X = log p_Z(f(x)) + log|det J_f|。

Planar flow: f(x) = x + u h(w^T x + b)，其雅可比
    J = I + u h'(w^T x + b) w^T
由 rank-1 行列式引理 det(I + a b^T) = 1 + b^T a：
    det J = 1 + h'(w^T x+b) w^T u
把 O(d^3) 的行列式降到 O(d)。

本脚本验证：
1. rank-1 引理给出的 det J 与数值 det 一致；
2. 变换的可逆性（数值求逆精度）；
3. 密度变换公式：由 p_Z 采样经 f 变换，经验密度与解析 p_X 一致（一维）。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(29)

# Planar flow 参数
d = 5
w = rng.normal(0, 0.5, d)
u = rng.normal(0, 0.5, d)
b = 0.3
h = lambda a: np.tanh(a)
dh = lambda a: 1 - np.tanh(a) ** 2


def f_jac(x):
    """返回 f(x) 与 det J（rank-1 引理解析）"""
    a = w @ x + b
    fx = x + u * h(a)
    det = 1 + dh(a) * (w @ u)
    return fx, det


# ---- 1. rank-1 行列式引理核验 ----
print("=== 1. rank-1 引理 det J ===")
errs = []
for _ in range(200):
    x = rng.normal(size=d)
    fx, det_analytic = f_jac(x)
    a = w @ x + b
    J = np.eye(d) + np.outer(u * dh(a), w)
    det_numeric = np.linalg.det(J)
    errs.append(abs(det_analytic - det_numeric))
print(f"解析 det 与数值 det 最大误差 = {max(errs):.2e}")
print(f"示例: det = {det_analytic:.6f} (数值 {det_numeric:.6f})")

# ---- 2. 可逆性：一维 Newton 求逆 ----
# 一维 planar: f(x)=x+u tanh(wx+b)，导数 1+u w sech^2(wx+b)，单调当 |uw|<1
w1, u1, b1 = 0.8, 0.5, 0.0
assert abs(w1 * u1) < 1, "需单调可逆"
f1 = lambda x: x + u1 * np.tanh(w1 * x + b1)
df1 = lambda x: 1 + u1 * w1 * (1 - np.tanh(w1 * x + b1) ** 2)


def f1_inv(z, iters=60):
    x = z.copy()
    for _ in range(iters):
        x = x - (f1(x) - z) / df1(x)
    return x


z_test = rng.normal(0, 1.5, 1000)
x_back = f1_inv(f1(z_test))
print("\n=== 2. 数值可逆性 ===")
print(f"f^-1(f(x)) 最大误差 = {np.max(np.abs(x_back - z_test)):.2e}")

# ---- 3. 密度变换公式（一维）----
# p_Z=N(0,1), X=f(Z)；解析 p_X(x)=p_Z(f^-1(x))/|f'(f^-1(x))|
N = 200000
z = rng.normal(0, 1, N)
x = f1(z)
xx = np.linspace(-2.5, 2.5, 200)
x_inv = f1_inv(xx)
pZ = np.exp(-0.5 * x_inv ** 2) / np.sqrt(2 * np.pi)
pX_analytic = pZ / df1(x_inv)
hist, edges = np.histogram(x, bins=200, density=True, range=(-2.5, 2.5))
centers = (edges[:-1] + edges[1:]) / 2
print("\n=== 3. 密度变换 p_X = p_Z(f^-1 x)/|f'| ===")
print(f"经验密度 vs 解析密度 MAE = {np.mean(np.abs(hist - pX_analytic)):.5f}")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
ax = axes[0]
ax.semilogy(range(1, len(errs) + 1), np.array(errs) + 1e-18, color='tab:blue')
ax.set_xlabel('试验'); ax.set_ylabel('|det 解析 - det 数值|'); ax.set_title('(a) rank-1 引理精确性'); ax.grid(alpha=0.3)

ax = axes[1]
xs = np.linspace(-2.5, 2.5, 300)
ax.plot(xs, f1(xs), 'b-', lw=2, label='f(x)'); ax.plot(xs, xs, 'k--', label='恒等')
ax.set_xlabel('x'); ax.set_ylabel('z=f(x)'); ax.set_title('(b) Planar flow 单调可逆'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[2]
ax.plot(centers, hist, alpha=0.7, color='tab:blue', label='变换后经验密度')
ax.plot(xx, pX_analytic, 'r-', lw=2, label='解析 p_X')
ax.set_xlabel('x'); ax.set_title('(c) 密度变换公式核验'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig_04_12_normalizing_flow_jacobian.png'), dpi=130, bbox_inches='tight')
print("配图已保存")
