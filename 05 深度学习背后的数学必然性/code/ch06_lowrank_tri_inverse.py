"""
“对角+低秩”三角阵的高效求逆
参考：苏剑林《“对角+低秩”三角阵的高效求逆方法》
      https://spaces.ac.cn/archives/11072

问题：
      T = Λ + (Q K^T) ⊙ M_-,   M_- 为严格下三角掩码，n >> d.
  T 是下三角阵，但 (QK^T)⊙M_- 不是“对角+低秩”的，不能直接用 Woodbury。
  利用分块下三角求逆 + 低秩结构，可以把它降到 O(n^2)；
  若只要 T^{-1} V，则只需 O(n)。

分块恒等式：
      [A 0; C B]^{-1} = [A^{-1} 0; -B^{-1} C A^{-1} B^{-1}]
  递归变量缓存 K^T T^{-1}，每步只做 O(l) 的运算。

运行：python ch06_lowrank_tri_inverse.py
"""

import numpy as np
import time
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

rng = np.random.default_rng(0)


def build_T(n, d):
    Q = rng.standard_normal((n, d)) / np.sqrt(d)
    K = rng.standard_normal((n, d)) / np.sqrt(d)
    T = np.tril(Q @ K.T, -1) + np.eye(n)
    return Q, K, T


def inverse_recursive(Q, K, T, c):
    n, d = Q.shape
    Y = np.zeros((n, n))
    Z = np.zeros((d, n))
    for l in range(0, n, c):
        r = min(c, n - l)
        Y[l:l + r, l:l + r] = np.linalg.inv(T[l:l + r, l:l + r])
        if l > 0:
            Y[l:l + r, :l] = -Y[l:l + r, l:l + r] @ Q[l:l + r] @ Z[:, :l]
        Z[:, :l + r] += K[l:l + r].T @ Y[l:l + r, :l + r]
    return Y


def matvec_recursive(Q, K, T, V, c):
    n, d = Q.shape
    Y = np.zeros((n, d))
    Z = np.zeros((d, d))
    for l in range(0, n, c):
        r = min(c, n - l)
        X = np.linalg.inv(T[l:l + r, l:l + r])
        Y[l:l + r] = X @ (V[l:l + r] - Q[l:l + r] @ Z)
        Z += K[l:l + r].T @ Y[l:l + r]
    return Y


n, d, c = 800, 40, 100
Q, K, T = build_T(n, d)
Y = inverse_recursive(Q, K, T, c)
err = np.linalg.norm(Y @ T - np.eye(n)) / np.sqrt(n)
print('=== O(n^2) 求逆 ===')
print(f'n={n}, d={d}, chunk={c}')
print(f'||Y T - I||_F / sqrt(n) = {err:.2e}')

V = rng.standard_normal((n, d))
YV = matvec_recursive(Q, K, T, V, c)
err_v = np.linalg.norm(T @ YV - V) / np.linalg.norm(V)
print(f'||T (T^-1 V) - V|| / ||V|| = {err_v:.2e}')

# 复杂度对比
sizes = [200, 400, 800]
# 预热，避免 LAPACK 首次调用的初始化开销污染计时
Qw, Kw, Tw = build_T(40, d)
np.linalg.inv(Tw); inverse_recursive(Qw, Kw, Tw, c)
times_exact, times_rec = [], []
for nn in sizes:
    Q, K, T = build_T(nn, d)
    te, tr = [], []
    for _ in range(3):
        t0 = time.perf_counter(); np.linalg.inv(T); t1 = time.perf_counter()
        te.append(t1 - t0)
        t0 = time.perf_counter(); inverse_recursive(Q, K, T, c); t1 = time.perf_counter()
        tr.append(t1 - t0)
    times_exact.append(float(np.median(te)))
    times_rec.append(float(np.median(tr)))
    print(f'n={nn:>4d}: 精确求逆 {times_exact[-1]*1e3:.1f} ms，递归 {times_rec[-1]*1e3:.1f} ms')

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

ax = axes[0]
ax.loglog(sizes, times_exact, 'o-', label=r'$\mathrm{inv}(T)$，$O(n^3)$')
ax.loglog(sizes, times_rec, 's--', label='分块递归，$O(n^2)$')
ax.set_xlabel('矩阵规模 n')
ax.set_ylabel('耗时 / s')
ax.set_title('求逆耗时对比')
ax.legend()
ax.grid(alpha=0.3, which='both')

ax = axes[1]
ax.bar(['逆矩阵误差', '矩阵-向量误差'], [err, err_v])
ax.set_yscale('log')
ax.set_ylabel('归一化残差')
ax.set_title('递归格式的数值精度')
ax.grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('fig_05_06_lowrank_tri_inverse.png', dpi=150)
print('\n图已保存：fig_05_06_lowrank_tri_inverse.png')
