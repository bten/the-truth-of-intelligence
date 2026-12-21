"""
mcsgn 的多重身份：平方根、逆平方根与任意 r 次方根
参考：苏剑林
  《矩阵符号函数mcsgn能计算什么？》      https://spaces.ac.cn/archives/11056
  《矩阵平方根和逆平方根的高效计算》      https://spaces.ac.cn/archives/11158
  《矩阵r次方根和逆r次方根的高效计算》    https://spaces.ac.cn/archives/11175

核心恒等式：
  mcsgn([0 A; B 0]) = [0, A(BA)^{-1/2}; B(AB)^{-1/2}, 0]
于是取 A=P,B=I 得
  mcsgn([0 P; I 0]) = [0, P^{1/2}; P^{-1/2}, 0].
更一般地，迭代
  G_{t+1} = G_t (a I + b P_t + c P_t^2)^s
  P_{t+1} = (a I + b P_t + c P_t^2)^r P_t
收敛到 G P^{-s/r}，取 G=P,s=r-1 即得 P^{1/r}。

运行：python ch06_matrix_root.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)


def mcsgn_exact(M):
    vals, vecs = np.linalg.eig(M)
    return np.real(vecs @ np.diag(np.sign(np.real(vals))) @ np.linalg.inv(vecs))


def msign_exact(M):
    U, s, Vh = np.linalg.svd(M, full_matrices=False)
    return U @ np.diag(np.sign(s)) @ Vh


def sqrt_invsqrt_via_mcsgn(P):
    """[0 P; I 0] 的 mcsgn 一次性读出 P^{1/2} 与 P^{-1/2}。"""
    n = P.shape[0]
    M = np.block([[np.zeros((n, n)), P], [np.eye(n), np.zeros((n, n))]])
    S = mcsgn_exact(M)
    return S[:n, n:], S[n:, :n]


def msqrt_iter(P, steps=8):
    """只求平方根，用 Y, YZ 迭代，避免 P^{-1/2} 的数值爆炸。"""
    n = P.shape[0]
    t = np.trace(P)
    YZ = P / t
    Y = YZ.copy()
    I = np.eye(n)
    coefs = [(8.287212018, -23.59588652, 17.30038731),
             (4.107059112, -2.947849917, 0.544843108),
             (3.948690853, -2.908902116, 0.551819139),
             (3.318419657, -2.488488024, 0.510048940),
             (2.300652020, -1.668903985, 0.418807312),
             (1.891301408, -1.267995827, 0.376804089),
             (1.875, -1.25, 0.375)]
    for a, b, c in (coefs[:steps] + coefs[-1:] * max(steps - 7, 0)):
        a, b, c = a / 1.01, b / 1.01 ** 3, c / 1.01 ** 5
        W = a * I + b * YZ + c * YZ @ YZ
        Y, YZ = W @ Y, W @ W @ YZ
    return Y * t ** 0.5


def matmul_invroot(G, P, r, s=1, steps=8):
    """返回 G P^{-s/r}。系数取文章 r=2,4 的贪心解（并做 1.01 缩放）。"""
    coefs = {
        2: [(7.42487, -18.3958, 12.8967), (3.48773, -2.33004, 0.440469),
            (2.77661, -2.07064, 0.463023), (1.99131, -1.37394, 0.387593),
            (15 / 8, -5 / 4, 3 / 8)],
        4: [(3.85003, -10.8539, 8.61893), (1.80992, -0.587778, 0.0647852),
            (1.50394, -0.594516, 0.121161), (45 / 32, -9 / 16, 5 / 32)],
    }[r]
    n = P.shape[0]
    I = np.eye(n)
    t = np.sqrt(np.sum(P * P.T))
    P = P / t
    for a, b, c in (coefs[:steps] + coefs[-1:] * max(steps - len(coefs), 0)):
        a, b, c = a / 1.01, b / 1.01 ** (r + 1), c / 1.01 ** (2 * r + 1)
        W = a * I + b * P + c * P @ P
        W1, W2 = np.linalg.matrix_power(W, s), np.linalg.matrix_power(W, r)
        G, P = G @ W1, P @ W2
    return G * t ** (-s / r)


d = 60
X = rng.standard_normal((d, d)) / np.sqrt(d)
P = X @ X.T + 0.05 * np.eye(d)
s_exact = np.linalg.eigvalsh(P)

# 1) mcsgn 的代数性质
M = rng.standard_normal((d, d))
S = mcsgn_exact(M)
print('=== mcsgn ===')
print(f'||mcsgn(M)^2 - I||_F = {np.linalg.norm(S @ S - np.eye(d)):.2e}')

# 2) 平方根 / 逆平方根
sq, invsq = sqrt_invsqrt_via_mcsgn(P)
err_sq = np.linalg.norm(sq @ sq - P) / np.linalg.norm(P)
err_inv = np.linalg.norm(invsq @ P @ invsq - np.eye(d))
print('\n=== 平方根 / 逆平方根 ===')
print(f'平方根相对误差 {err_sq:.2e}；逆平方根误差 {err_inv:.2e}')
print(f'迭代平方根误差 {np.linalg.norm(msqrt_iter(P) @ msqrt_iter(P) - P) / np.linalg.norm(P):.2e}')

# 3) 任意 r 次方根：G=P, s=r-1 -> P^{1/r}
print('\n=== r 次方根 ===')
for r in [2, 4]:
    root = matmul_invroot(P.copy(), P.copy(), r, s=r - 1, steps=6)
    err = np.linalg.norm(np.linalg.matrix_power(root, r) - P) / np.linalg.norm(P)
    print(f'r={r}: ||(P^(1/{r}))^{r} - P|| / ||P|| = {err:.2e}')

# 4) 收敛曲线
steps_list = list(range(1, 9))
errs2, errs4 = [], []
for st in steps_list:
    e2 = matmul_invroot(np.eye(d), P.copy(), 2, s=1, steps=st)
    e4 = matmul_invroot(P.copy(), P.copy(), 4, s=3, steps=st)
    errs2.append(np.linalg.norm(e2 @ P - np.eye(d)))
    errs4.append(np.linalg.norm(np.linalg.matrix_power(e4, 4) - P) / np.linalg.norm(P))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ax.semilogy(steps_list, errs2, 'o-', label=r'$P^{-1/2}$ 误差')
ax.semilogy(steps_list, errs4, 's--', label=r'$P^{1/4}$ 误差')
ax.set_xlabel('迭代步数')
ax.set_ylabel('相对/绝对误差')
ax.set_title('Newton–Schulz 型迭代的收敛')
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
ax.hist(s_exact, bins=20, alpha=0.7, label='P 的特征值')
ax.set_xlabel('特征值')
ax.set_ylabel('频数')
ax.set_title('测试矩阵 P 的谱（条件数适中）')
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_05_06_matrix_root.png', dpi=150)
print('\n图已保存：fig_05_06_matrix_root.png')
