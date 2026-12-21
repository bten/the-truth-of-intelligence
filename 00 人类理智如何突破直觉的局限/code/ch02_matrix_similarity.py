"""新理解矩阵：矩阵乘法的结合律来源、几何基变换与相似不变量。
对应文章：archives/1765, 1768, 1777, 1841
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))  # 图片保存到脚本所在分册目录

rng = np.random.default_rng(2026)

# 1) 由 (AB)x = A(Bx) 必须成立导出 2x2 矩阵乘法公式
A = np.array([[1.0, 3.0], [3.0, 1.0]])
B = np.array([[3.0, 2.0], [1.0, 3.0]])
x = np.array([2.0, 2.0])
lhs = (A @ B) @ x
rhs = A @ (B @ x)
print('结合律 (AB)x = A(Bx) 残差 =', np.max(np.abs(lhs - rhs)))
print('A@B =\n', A @ B)

# 2) 几何理解：A 的列向量是新基，y=Ax 是把 x 从 A 基坐标变到直角坐标
print('A 的列基 =', A[:, 0], A[:, 1])
print('x=[2,2] 在 A 基下 -> 直角坐标 Ax =', A @ x)

# 3) 相似矩阵：B = P^{-1} A P 保持特征值、迹、行列式
P = np.array([[2.0, 1.0], [1.0, 1.5]])
Bs = np.linalg.inv(P) @ A @ P
print('相似变换特征值 A =', np.linalg.eigvals(A))
print('相似变换特征值 B =', np.linalg.eigvals(Bs))
print('迹差 =', abs(np.trace(A) - np.trace(Bs)),
      ' 行列式差 =', abs(np.linalg.det(A) - np.linalg.det(Bs)))

# 4) 二次型化简：x^T A x + 2 b^T x + c=0，对称化中心 x0 = A^{-1} b
b = np.array([3.0, 1.0]); c = -1.0
x0 = np.linalg.solve(A + A.T, 2 * b)
print('二次型对称中心 x0 = 2(A+A^T)^{-1} b =', x0, ' 对称情形 A^{-1}b =', np.linalg.solve(A, b))
k = x0 @ A @ x0 - c
print('化简后常数 k =', k, ' 特征值 =', np.linalg.eigvalsh(A))

# 5) 可视化：原二次曲线（椭圆/双曲）与其主轴
fig, ax = plt.subplots(figsize=(6, 5))
xx = np.linspace(-6, 6, 400); yy = np.linspace(-6, 6, 400)
X, Y = np.meshgrid(xx, yy)
F = A[0,0]*X**2 + (A[0,1]+A[1,0])*X*Y + A[1,1]*Y**2 + 2*b[0]*X + 2*b[1]*Y + c
ax.contour(X, Y, F, levels=[0], colors=['#1f77b4'])
vals, vecs = np.linalg.eigh(A)
for i in range(2):
    v = vecs[:, i]
    tt = np.linspace(-5, 5, 50)
    pts = x0[:, None] + np.outer(v, tt)
    ax.plot(pts[0], pts[1], '--', alpha=0.6, label='主轴 λ=%.2f' % vals[i])
ax.plot(x0[0], x0[1], 'ro', label='中心')
ax.set_xlim(-6, 6); ax.set_ylim(-6, 6); ax.set_aspect('equal')
ax.set_title('相似变换与二次型化简（ archives/1765,1768,1777,1841 ）')
ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig('fig_00_02_matrix_similarity.png', dpi=120)
print('图片已保存 fig_00_02_matrix_similarity.png')
