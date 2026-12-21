# -*- coding: utf-8 -*-
"""
第2章 前沿进展配套代码：范数的乘性、四元数与高维旋转
复现 archives/2723、2291、2224、2219 的核心：
1) |z1*z2|=|z1||z2| 给出勾股数/二次齐次不定方程的整数通解；
2) 四元数 q=(cos(theta/2), n*sin(theta/2)) 通过 q v q^{-1} 给出三维旋转，与 Rodrigues 矩阵一致；
3) 三维叉积可由四元数乘法自然产生；
4) 高维中 n-1 个向量的"叉积"由行列式给出，与其余向量正交且范数为 Gram 行列式平方根。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
rng = np.random.default_rng(20261205)

# --- 1) 复数范数乘性与勾股数通解 ---
def pythagorean(m, n):
    return m*m - n*n, 2*m*n, m*m + n*n

bad = 0
for m in range(2, 12):
    for n in range(1, m):
        x, y, z = pythagorean(m, n)
        bad += (x*x + y*y != z*z)
triples = [pythagorean(m, n) for m in range(2, 8) for n in range(1, m) if n < m]
print('勾股数通解错误数 =', bad, '  样例 =', triples[:4])
z1, z2 = 3+4j, 5-12j
print('复数范数乘性误差 =', abs(abs(z1*z2) - abs(z1)*abs(z2)))

# --- 2) 四元数与 Rodrigues 旋转矩阵 ---
def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])

def qrot(q, v):
    qc = np.array([q[0], -q[1], -q[2], -q[3]])
    return qmul(qmul(q, np.array([0.0, *v])), qc)[1:]

def rodrigues(axis, theta):
    n = axis / np.linalg.norm(axis)
    x, y, z = n
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(theta)*K + (1-np.cos(theta))*(K @ K)

axis = np.array([1.0, 2.0, 3.0])
axis /= np.linalg.norm(axis)
v = np.array([0.7, -1.3, 2.2])
angles = np.linspace(0, 2*np.pi, 60)
errs = []
for th in angles:
    q = np.array([np.cos(th/2), *(np.sin(th/2)*axis)])
    errs.append(np.linalg.norm(qrot(q, v) - rodrigues(axis, th) @ v))
print('四元数旋转 vs Rodrigues 最大误差 =', max(errs))

# --- 3) 三维叉积 = 四元数乘法虚部 ---
a = np.array([1.0, 0.0, 0.0])
b = np.array([0.0, 1.0, 0.0])
cross_ab = qmul(np.array([0.0, *a]), np.array([0.0, *b]))[1:]
print('q_a q_b 虚部 =', cross_ab, ' np.cross =', np.cross(a, b))

# --- 4) 高维叉积（n-1 个向量 -> 正交补）---
def high_cross(vectors):
    A = np.array(vectors)            # (n-1) x n
    out = np.empty(A.shape[1])
    for j in range(A.shape[1]):
        sub = np.delete(A, j, axis=1)
        out[j] = (-1)**j * np.linalg.det(sub)
    return out

V = rng.standard_normal((4, 5))
c = high_cross(V)
orth = np.max(np.abs(V @ c))
gram = np.linalg.det(V @ V.T)
print('高维叉积正交性最大残差 =', orth, ' 范数平方 vs Gram =', c @ c, gram)

# --- 可视化 ---
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
t = np.linspace(0, 2*np.pi, 400)
ax[0].plot(np.cos(t), np.sin(t), c='#5470c6', label='单位圆')
for (x, y, z) in triples[:8]:
    ax[0].scatter(x/z, y/z, s=28, c='#c23531')
ax[0].set_title('勾股数 = 单位圆上有理点')
ax[0].set_aspect('equal'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)

ax[1].plot(angles, errs, c='#2f9e44')
ax[1].set_yscale('log')
ax[1].set_title('四元数旋转 vs Rodrigues 误差')
ax[1].set_xlabel('theta'); ax[1].grid(alpha=.3)

labels = ['正交残差', '|c|^2-Gram']
vals = [orth, abs(c @ c - gram)]
ax[2].bar(labels, vals, color=['#91cc75', '#fac858'])
ax[2].set_yscale('log')
ax[2].set_title('高维叉积的两项验证')

fig.suptitle('范数乘性 → 四元数 → 高维叉积：同一条几何主线')
fig.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_02_norm_quaternion_rotation.png')
fig.savefig(out, dpi=140)
print('已生成', out)
