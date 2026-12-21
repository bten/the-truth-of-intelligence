# -*- coding: utf-8 -*-
"""
第4章 前沿进展配套代码：行列式、体积与矩阵不等式
复现 archives/2383（Jacobi 行列式求导）、2208/2215（体积=行列式、Hadamard 不等式）、
2195（判别式法判定正定）、2242（不确定性原理的矩阵形式）、2020（对称多项式初等表示）。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
rng = np.random.default_rng(318)

# --- 1) Jacobi 公式 d/dt det A = det A * tr(A^{-1} A') ---
def diff_jacobi_test(n=4):
    A0 = rng.standard_normal((n, n)) + n*np.eye(n)
    dA = rng.standard_normal((n, n))
    h = 1e-6
    num = (np.linalg.det(A0 + h*dA) - np.linalg.det(A0 - h*dA))/(2*h)
    ana = np.linalg.det(A0)*np.trace(np.linalg.inv(A0) @ dA)
    return num, ana
num, ana = diff_jacobi_test()
print('Jacobi 公式：数值 =', num, ' 解析 =', ana, ' 相对误差 =', abs(num-ana)/abs(ana))

# --- 2) Hadamard 不等式 det(A)^2 <= prod ||col_i||^2 ---
ratios = []
for _ in range(400):
    A = rng.standard_normal((4, 4))
    det2 = np.linalg.det(A)**2
    prod = np.prod(np.sum(A**2, axis=0))
    ratios.append(det2/prod)
ratios = np.array(ratios)
print('Hadamard 比值最大值 =', ratios.max(), ' 是否有越界 =', np.any(ratios > 1+1e-9))

# --- 3) 判别式法判定正定：f(t)=y^T A y + 2 b^T y t + d t^2 ---
A = np.array([[5., 2., -4.], [2., 1., -2.], [-4., -2., 5.]])
S = A[:2, :2]; b = A[:2, 2:3].ravel(); d = A[2, 2]
# 判别式 <=0 等价于 d - b^T S^{-1} b >= 0（Schur 补）
schur = d - b @ np.linalg.inv(S) @ b
print('Schur 补 =', schur, ' 最小特征值 =', np.linalg.eigvalsh(A).min(),
      ' 主子式 =', [np.linalg.det(A[:k, :k]) for k in (1, 2, 3)])

# --- 4) 不确定性原理矩阵形式 ---
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]])
sz = np.array([[1, 0], [0, -1]], dtype=complex)
mins = []
for _ in range(500):
    v = rng.standard_normal(2) + 1j*rng.standard_normal(2)
    v /= np.linalg.norm(v)
    for X, Y in [(sx, sy), (sx, sz), (sy, sz)]:
        ex = np.vdot(v, X @ v).real
        ey = np.vdot(v, Y @ v).real
        dx2 = np.vdot(v, (X-ex*np.eye(2)) @ (X-ex*np.eye(2)) @ v).real
        dy2 = np.vdot(v, (Y-ey*np.eye(2)) @ (Y-ey*np.eye(2)) @ v).real
        comm = np.vdot(v, (X@Y - Y@X) @ v)
        lhs = dx2*dy2
        rhs = 0.25*abs(comm)**2
        mins.append(lhs/rhs if rhs > 1e-12 else np.nan)
mins = np.array(mins)
print('不确定性比值 min =', np.nanmin(mins), ' 理论下界 = 1')

# --- 5) 对称多项式初等表示（Newton 恒等式检验）---
vars_ = np.array([1.7, -0.6, 2.3])
e1 = vars_.sum()
e2 = vars_[0]*vars_[1] + vars_[0]*vars_[2] + vars_[1]*vars_[2]
e3 = np.prod(vars_)
p1, p2, p3 = vars_.sum(), (vars_**2).sum(), (vars_**3).sum()
print('Newton 恒等式残差 =', [p1-e1, p2-(e1*p1-2*e2), p3-(e1*p2-e2*p1+3*e3)])

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].hist(ratios, bins=30, color='#5470c6')
ax[0].axvline(1, color='#c23531', ls='--')
ax[0].set_title('Hadamard 比值 <= 1')
ax[1].bar(['Jacobi', 'Schur补', '不确定性min'],
          [abs(num-ana)/abs(ana), schur, np.nanmin(mins)], color=['#91cc75', '#fac858', '#c23531'])
ax[1].set_yscale('log'); ax[1].set_title('三项验证（越接近理论越好）')
ax[2].plot([1, 2, 3], [p1, p2, p3], 'o-', label='幂和 p_k')
ax[2].plot([1, 2, 3], [e1, e1*p1-2*e2, e1*p2-e2*p1+3*e3], 's--', label='Newton 递推')
ax[2].legend(fontsize=9); ax[2].set_title('对称多项式：初等表示')
fig.suptitle('行列式、体积与矩阵不等式')
fig.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_04_det_volume_inequality.png')
fig.savefig(out, dpi=140)
print('已生成', out)
