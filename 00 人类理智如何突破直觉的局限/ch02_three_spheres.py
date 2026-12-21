"""
三个球的交点坐标（三球交会定位） —— 数值验证
参考：苏剑林《三个球的交点坐标（三球交会定位）》 https://spaces.ac.cn/archives/10684

三球面方程 ‖x-o_i‖²=r_i² 两两相减消去二次项，得到根轴平面（radical
plane）；以 u=o12/|o12|、v=(o13-(o13·u)u)/|·|、w=u×v 建标准正交系后
    x=(r1²-r2²+a²)/(2a),  y=(r1²-r3²+b²-2bx+c²)/(2c),  z=±√(r1²-x²-y²)，
一般有两个关于三球心平面镜像对称的解；z²<0 表示三球无公共交点。
本脚本核验：交点残差、镜像对称、刚体协变性与存在性判据。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def trilaterate(o1, o2, o3, r1, r2, r3):
    """返回两个交点 (p_+, p_-) 与存在性余量 h2 = z²。"""
    o12, o13 = o2 - o1, o3 - o1
    u = o12 / np.linalg.norm(o12)
    v = o13 - o13 @ u * u
    c = np.linalg.norm(v)          # o3 到 u 轴的距离
    v = v / c
    w = np.cross(u, v)
    a, b = o12 @ u, o13 @ u
    x = (r1 ** 2 - r2 ** 2 + a ** 2) / (2 * a)
    y = (r1 ** 2 - r3 ** 2 + b ** 2 - 2 * b * x + c ** 2) / (2 * c)
    h2 = r1 ** 2 - x ** 2 - y ** 2
    base = x * u + y * v + o1      # 垂足：候选直线与球心平面的交点
    if h2 < 0:
        return base, base, h2
    z = np.sqrt(h2)
    return base + z * w, base - z * w, h2


def residual(p, centers, radii):
    return max(abs(np.linalg.norm(p - o) - r) for o, r in zip(centers, radii))


def make_figure(errs):
    o = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
    rr = 1.6
    pA, pB, _ = trilaterate(*o, rr, rr, rr)
    fig = plt.figure(figsize=(16, 4.8))

    ax = fig.add_subplot(131, projection='3d')          # (A) 三球与两交点
    th, ph = np.linspace(0, 2 * np.pi, 48), np.linspace(0, np.pi, 24)
    for i, col in enumerate(['#2b6cb0', '#e53e3e', '#38a169']):
        X = o[i, 0] + rr * np.outer(np.cos(th), np.sin(ph))
        Y = o[i, 1] + rr * np.outer(np.sin(th), np.sin(ph))
        Z = o[i, 2] + rr * np.outer(np.ones_like(th), np.cos(ph))
        ax.plot_surface(X, Y, Z, color=col, alpha=0.10, linewidth=0)
    ax.plot(*np.c_[pA, pB], 'k--', lw=1.3)
    ax.scatter(*pA, color='crimson', s=55, label='intersection $p_+$')
    ax.scatter(*pB, color='navy', s=55, label='intersection $p_-$')
    ax.scatter(o[:, 0], o[:, 1], o[:, 2], color='k', marker='^', s=45,
               label='sphere centers')
    xx, yy = np.meshgrid([-0.7, 2.7], [-0.7, 2.7])
    ax.plot_surface(xx, yy, np.zeros_like(xx), color='gray', alpha=0.12,
                    linewidth=0)
    ax.set_title('(A) Three spheres, two mirror solutions', fontsize=10)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.legend(fontsize=7); ax.view_init(22, 32)
    ax2 = fig.add_subplot(132)                           # (B) 存在性余量 z²
    r3s = np.linspace(0.2, 4.0, 400)
    hs = np.array([trilaterate(*o, rr, rr, r)[2] for r in r3s])
    ax2.plot(r3s, hs, color='#2b6cb0')
    ax2.axhline(0, color='k', lw=0.8)
    ax2.fill_between(r3s, 0, hs, where=hs >= 0, color='#38a169', alpha=0.20,
                     label='$z^2\\geq0$: real intersection')
    ax2.fill_between(r3s, 0, hs, where=hs < 0, color='#e53e3e', alpha=0.15,
                     label='$z^2<0$: no intersection')
    ax2.set_xlabel('$r_3$'); ax2.set_ylabel('$z^2=r_1^2-x^2-y^2$')
    ax2.set_title('(B) Existence margin $z^2$ vs. $r_3$', fontsize=10)
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
    ax3 = fig.add_subplot(133)                           # (C) 残差分布
    ax3.hist(np.log10(np.maximum(errs, 1e-17)), bins=30, color='#805ad5',
             alpha=0.85)
    ax3.set_xlabel('$\\log_{10}$(max residual)'); ax3.set_ylabel('count')
    ax3.set_title('(C) Residuals, 400 random cases', fontsize=10)
    ax3.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_00_02_three_spheres.png', dpi=150, bbox_inches='tight')
    print('图已保存：fig_00_02_three_spheres.png')


if __name__ == '__main__':
    rng = np.random.default_rng(2025)
    o1, o2 = np.array([1., 2., -3.]), np.array([2., 1., -1.])
    o3 = np.array([-3., 0., 2.])
    centers, radii = (o1, o2, o3), (4., 5., 6.)
    pA, pB, h2 = trilaterate(*centers, *radii)
    resid = max(residual(p, centers, radii) for p in (pA, pB))
    print(f'[1] 文中例子：z²={h2:.6f}，两解间距 {np.linalg.norm(pA - pB):.6f}'
          f'（=2√z²={2 * np.sqrt(h2):.6f}），最大残差 {resid:.2e}')
    nrm = np.cross(o2 - o1, o3 - o1)
    nrm = nrm / np.linalg.norm(nrm)
    dA, dB = nrm @ (pA - o1), nrm @ (pB - o1)
    print(f'[2] 镜像对称：有向距离之和 {abs(dA + dB):.2e}，中点面距 '
          f'{abs(nrm @ (0.5 * (pA + pB) - o1)):.2e}')
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    Q[:, 0] *= np.sign(np.linalg.det(Q))     # 保证旋转（det=+1）
    t = rng.standard_normal(3)
    pA2, _, _ = trilaterate(Q @ o1 + t, Q @ o2 + t, Q @ o3 + t, *radii)
    err = min(np.linalg.norm(pA2 - (Q @ p + t)) for p in (pA, pB))
    print(f'[3] 刚体协变：旋转平移后重算，与变换后解的最大偏差 {err:.2e}')
    errs = []
    for _ in range(400):
        tgt, oo = rng.uniform(-2, 2, 3), rng.uniform(-2, 2, (3, 3))
        rs = tuple(np.linalg.norm(tgt - oo[i]) for i in range(3))
        qA, qB, _ = trilaterate(*oo, *rs)
        errs.append(min(residual(qA, oo, rs), residual(qB, oo, rs)))
    errs = np.array(errs)
    no_sol = sum(trilaterate(*rng.uniform(-3, 3, (3, 3)),
                             *rng.uniform(0.5, 4.0, 3))[2] < 0
                 for _ in range(1000))
    print(f'[4] 400 组随机精确半径：最大残差 {errs.max():.2e}；'
          f'1000 组随机半径中 {no_sol} 组 z²<0')
    make_figure(errs)
