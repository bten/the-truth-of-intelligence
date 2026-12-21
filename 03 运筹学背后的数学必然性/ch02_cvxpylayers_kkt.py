"""验证 cvxpylayers 的数学核心：可微凸优化层的 KKT 隐函数微分。

依据 Agrawal et al. NeurIPS 2019《Differentiable Convex Optimization Layers》：
对参数化 QP  x*(θ) = argmin 0.5 x^T P x + q(θ)^T x  s.t. A x = b(θ)，
最优解满足 KKT 条件。把 KKT 视为隐函数 F(x*, ν*; θ)=0，对 θ 求导得
    [P  A^T][dx*/dθ]     [-d∇q/dθ]
    [A  0  ][dν*/dθ] = - [d(b-Ax)/dθ]
解这个线性系统即得解的灵敏度（反向传播所需）。
本脚本对比隐函数解析导数与有限差分，并展示最优化层如何嵌入学习。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(2)
n, m = 4, 2
P = np.eye(n) * 1.5 + 0.3 * np.random.randn(n, n)
P = P.T @ P                      # 保证正定
P = 0.5 * (P + P.T)
A = np.random.randn(m, n)


def solve_qp(q, b):
    """解等式约束 QP 的 KKT 系统，返回 (x*, ν*)。"""
    KKT = np.block([[P, A.T], [A, np.zeros((m, m))]])
    rhs = np.concatenate([-q, b])
    sol = np.linalg.solve(KKT, rhs)
    return sol[:n], sol[n:]


def implicit_dx(q, b):
    """KKT 隐函数微分：∂x*/∂b（对 b 的每个分量）。"""
    KKT = np.block([[P, A.T], [A, np.zeros((m, m))]])
    # F = [P x + q + A^T ν; A x - b]; ∂F/∂b = [0; -I]
    dF_db = np.vstack([np.zeros((n, m)), -np.eye(m)])
    dsol = -np.linalg.solve(KKT, dF_db)   # (n+m, m)
    return dsol[:n]                       # ∂x*/∂b


q0 = np.random.randn(n)
b0 = np.random.randn(m)
x0, nu0 = solve_qp(q0, b0)
dx_implicit = implicit_dx(q0, b0)

# 有限差分核对
eps = 1e-6
dx_fd = np.zeros((n, m))
for j in range(m):
    bp = b0.copy(); bp[j] += eps
    bm = b0.copy(); bm[j] -= eps
    dx_fd[:, j] = (solve_qp(q0, bp)[0] - solve_qp(q0, bm)[0]) / (2 * eps)

err = np.abs(dx_implicit - dx_fd).max()
print(f"隐函数解析导数 ∂x*/∂b 与有限差分最大误差 = {err:.2e}")
print(f"KKT 驻点残差 ||Px*+q+A^Tν*|| = {np.linalg.norm(P@x0 + q0 + A.T@nu0):.2e}")
print(f"约束满足 ||Ax*-b|| = {np.linalg.norm(A@x0 - b0):.2e}")

# 展示"学习一个 QP 层"：目标是让 x* 逼近目标 x_target，学习参数 q
# 目标取为某个可行 QP 的解（保证落在 Ax=b 的可行域内）
x_target, _ = solve_qp(np.array([0.5, -1.0, 0.3, 0.7]), b0)
q = np.zeros(n)
lr = 0.1
losses = []
for _ in range(200):
    x_star, _ = solve_qp(q, b0)
    grad_loss = 2 * (x_star - x_target)
    # 用隐函数 ∂x*/∂q = -KKT^{-1} [I;0] 的前 n 行
    KKT = np.block([[P, A.T], [A, np.zeros((m, m))]])
    dF_dq = np.vstack([np.eye(n), np.zeros((m, n))])
    dx_dq = -np.linalg.solve(KKT, dF_dq)[:n]
    grad_q = dx_dq.T @ grad_loss
    q -= lr * grad_q
    losses.append(np.sum((x_star - x_target) ** 2))

x_final, _ = solve_qp(q, b0)
print(f"学习 200 步后 ||x*-x_target|| = {np.linalg.norm(x_final-x_target):.4f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
im = axes[0].imshow(dx_implicit, cmap='coolwarm', aspect='auto')
axes[0].set_title('KKT 隐函数导数 ∂x*/∂b')
axes[0].set_xlabel('b 的分量'); axes[0].set_ylabel('x* 的分量')
plt.colorbar(im, ax=axes[0], fraction=0.046)

axes[1].plot(losses, 'b-', lw=2)
axes[1].set_yscale('log')
axes[1].set_title('把 QP 当作可微层来学习参数 q')
axes[1].set_xlabel('迭代步'); axes[1].set_ylabel('||x* - target||²')
axes[1].grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('fig_03_02_cvxpylayers_kkt.png', dpi=150)
plt.show()
