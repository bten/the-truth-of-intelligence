"""
黎曼度量与测地线 —— 数值验证
参考：苏剑林《理解黎曼几何》1~4
  1. 一条几何之路        https://spaces.ac.cn/archives/3963
  2. 从勾股定理到黎曼度量  https://spaces.ac.cn/archives/3969
  3. 测地线              https://spaces.ac.cn/archives/3977
  4. 联络和协变导数      https://spaces.ac.cn/archives/3998

核心事实：ds² = g_{μν} dx^μ dx^ν 就是"当地的勾股定理"；半径 r 的球面
    ds² = r² dθ² + r² sin²θ dφ²
其 Christoffel 符号为 Γ^θ_{φφ} = -sinθcosθ、Γ^φ_{θφ} = cotθ，
测地线方程  x''^μ + Γ^μ_{αβ} x'^α x'^β = 0  的解恰好是大圆。
本脚本核验：度量行列式与体积元、局部直角标架、Christoffel 与数值导数、
测地线与解析大圆、测地线方程残差，以及"平坦空间极坐标"这个反例。
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz


def g_sphere(theta, r=1.0):
    """球面度量矩阵（坐标顺序 θ, φ）。"""
    return np.array([[r * r, 0.0],
                     [0.0, r * r * np.sin(theta) ** 2]])


def christoffel_sphere(theta):
    """球面 Christoffel 符号的解析值，G[a,b,c] = Γ^a_{bc}。"""
    G = np.zeros((2, 2, 2))
    G[0, 1, 1] = -np.sin(theta) * np.cos(theta)
    G[1, 0, 1] = G[1, 1, 0] = 1.0 / np.tan(theta)
    return G


def christoffel_numeric(theta, r=1.0, h=1e-5):
    """由 Γ^a_{bc} = ½ g^{as}(∂_b g_{sc} + ∂_c g_{sb} - ∂_s g_{bc}) 数值计算。"""
    g = g_sphere(theta, r)
    ginv = np.linalg.inv(g)
    dg = np.zeros((2, 2, 2))                       # dg[s,b,c] = ∂_b g_{sc}
    for b in range(2):
        e = np.zeros(2); e[b] = h
        dgb = (g_sphere(theta + e[0], r) - g_sphere(theta - e[0], r)) / (2 * h)
        dg[:, b, :] = dgb
    G = np.zeros((2, 2, 2))
    for a in range(2):
        for b in range(2):
            for c in range(2):
                G[a, b, c] = 0.5 * sum(
                    ginv[a, s] * (dg[s, b, c] + dg[s, c, b] - dg[b, s, c])
                    for s in range(2))
    return G


def xyz(theta, phi, r=1.0):
    """球面坐标到三维嵌入坐标。"""
    st = np.sin(theta)
    return np.array([r * st * np.cos(phi), r * st * np.sin(phi), r * np.cos(theta)])


def integrate_geodesic(theta0, phi0, dtheta0, dphi0, s_end, h=2e-4):
    """RK4 积分测地线方程，返回弧长数组与状态 [θ, φ, θ', φ']。"""
    n = int(round(s_end / h))
    Y = np.empty((n + 1, 4))
    Y[0] = [theta0, phi0, dtheta0, dphi0]

    def rhs(y):
        th, _, dth, dph = y
        st, ct = np.sin(th), np.cos(th)
        return np.array([dth, dph, st * ct * dph ** 2, -2 * ct / st * dth * dph])

    for i in range(n):
        y = Y[i]
        k1 = rhs(y)
        k2 = rhs(y + h / 2 * k1)
        k3 = rhs(y + h / 2 * k2)
        k4 = rhs(y + h * k3)
        Y[i + 1] = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.linspace(0.0, s_end, n + 1), Y


def main():
    # [1] 度量行列式、体积元与总面积
    theta_c, r_c = 1.1, 2.0
    g = g_sphere(theta_c, r_c)
    det = np.linalg.det(g)
    th = np.linspace(0, np.pi, 4001)
    ph = np.linspace(0, 2 * np.pi, 4001)
    vol = trapz(np.sin(th) * (2 * np.pi) * r_c ** 2, th)
    print(f'[1] 度量：r=2, θ=1.1 时 det g={det:.6f}，√det g={np.sqrt(det):.6f}；'
          f'球面总面积 ∫√det g dθdφ={vol:.6f}（4πr²={4 * np.pi * r_c ** 2:.6f}）')

    # [2] 局部直角标架 g = hᵀh，h 就是"当地坐标系"的雅可比矩阵
    h = np.diag([1.0, np.sin(theta_c)]) * r_c
    err_frame = np.max(np.abs(h.T @ h - g))
    dx = np.array([0.37, -0.21])
    lhs = (h @ dx) @ (h @ dx)
    rhs = dx @ g @ dx
    print(f'[2] 局部标架：max|hᵀh-g|={err_frame:.2e}；'
          f'|h dx|²={lhs:.12f} 与 dxᵀgdx={rhs:.12f} 之差 {abs(lhs - rhs):.2e}')

    # [3] Christoffel 解析式 vs 度规数值导数
    Ga = christoffel_sphere(theta_c)
    Gn = christoffel_numeric(theta_c)
    print(f'[3] Christoffel：Γ^θ_φφ={Ga[0, 1, 1]:.6f}，Γ^φ_θφ={Ga[1, 0, 1]:.6f}；'
          f'与数值导数公式的最大偏差 {np.max(np.abs(Ga - Gn)):.2e}')

    # [4] 测地线数值解 vs 解析大圆 x(s) = x0 cos s + v sin s
    th0, ph0, alpha, s_end = 1.0, 0.5, 0.9, 1.5
    s, Y = integrate_geodesic(th0, ph0, np.cos(alpha),
                              np.sin(alpha) / np.sin(th0), s_end)
    x0 = xyz(th0, ph0)
    e_th = np.array([np.cos(th0) * np.cos(ph0), np.cos(th0) * np.sin(ph0),
                     -np.sin(th0)])
    e_ph = np.array([-np.sin(ph0), np.cos(ph0), 0.0])
    v = np.cos(alpha) * e_th + np.sin(alpha) * e_ph
    exact = np.cos(s)[:, None] * x0 + np.sin(s)[:, None] * v
    num = np.array([xyz(Y[i, 0], Y[i, 1]) for i in range(len(s))])
    dev = np.max(np.linalg.norm(num - exact, axis=1))
    ang = np.arccos(np.clip(x0 @ xyz(Y[-1, 0], Y[-1, 1]), -1, 1))
    print(f'[4] 测地线 vs 大圆：三维最大偏差 {dev:.2e}；'
          f'终点球面角 {ang:.12f} 与弧长 s={s_end:.12f} 之差 {abs(ang - s_end):.2e}')

    # [5] 测地线方程残差与度量相容性
    dth = np.gradient(Y[:, 0], s, edge_order=2)
    dph = np.gradient(Y[:, 1], s, edge_order=2)
    ddth = np.gradient(dth, s, edge_order=2)
    ddph = np.gradient(dph, s, edge_order=2)
    th_s = Y[:, 0]
    res1 = (ddth - np.sin(th_s) * np.cos(th_s) * dph ** 2)[2:-2]
    res2 = (ddph + 2 * np.cos(th_s) / np.sin(th_s) * dth * dph)[2:-2]
    speed2 = dth ** 2 + np.sin(th_s) ** 2 * dph ** 2
    print(f'[5] 测地线方程残差（内点，二阶差分）：max|θ\'\'+Γ^θ_φφ φ\'²|={np.max(np.abs(res1)):.2e}，'
          f'max|φ\'\'+2Γ^φ_θφ θ\'φ\'|={np.max(np.abs(res2)):.2e}；'
          f'沿曲线 max|g_{{μν}}x\'^μx\'^ν-1|={np.max(np.abs(speed2 - 1)):.2e}')

    # [6] 平坦空间用极坐标：联络不为零，但测地线仍是直线
    t = np.linspace(0.0, 2.0, 20001)
    rr = np.hypot(1.0, t)
    pp = np.arctan2(t, 1.0)
    r1 = np.gradient(rr, t, edge_order=2); r2 = np.gradient(r1, t, edge_order=2)
    p1 = np.gradient(pp, t, edge_order=2); p2 = np.gradient(p1, t, edge_order=2)
    ferr = np.max(np.abs((r2 - rr * p1 ** 2)[2:-2])) + \
        np.max(np.abs((p2 + 2 * r1 * p1 / rr)[2:-2]))
    line_dev = np.max(np.abs(rr * np.cos(pp) - 1.0))
    print(f'[6] 平坦空间极坐标（直线 x=1）：测地线方程最大残差 {ferr:.2e}，'
          f'偏离直线 {line_dev:.2e}——非零联络不等于空间弯曲')

    # ---------------- 图 ----------------
    fig = plt.figure(figsize=(15.5, 4.6))

    ax = fig.add_subplot(131, projection='3d')
    u = np.linspace(0, 2 * np.pi, 60)
    vv = np.linspace(0, np.pi, 30)
    X = np.outer(np.cos(u), np.sin(vv))
    Yg = np.outer(np.sin(u), np.sin(vv))
    Z = np.outer(np.ones_like(u), np.cos(vv))
    ax.plot_surface(X, Yg, Z, color='#cbd5e0', alpha=0.25, linewidth=0)
    ax.plot(exact[:, 0], exact[:, 1], exact[:, 2], color='k', lw=1.2,
            ls='--', label='great circle (exact)')
    ax.plot(num[:, 0], num[:, 1], num[:, 2], color='#e53e3e', lw=2.2,
            label='RK4 geodesic')
    ax.scatter(*x0, color='#2b6cb0', s=40, label='start $x_0$')
    ax.quiver(*x0, *(0.35 * v), color='#38a169', lw=1.6, arrow_length_ratio=0.25)
    ax.set_title('(A) Geodesics on $S^2$ are great circles', fontsize=10)
    ax.legend(fontsize=7, loc='lower left'); ax.view_init(20, 35)
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')

    ax2 = fig.add_subplot(132)
    tt = np.linspace(0.35, 2.8, 60)
    ax2.plot(tt, -np.sin(tt) * np.cos(tt), color='#2b6cb0', lw=1.8,
             label=r'$\Gamma^\theta_{\varphi\varphi}$')
    ax2.plot(tt, 1 / np.tan(tt), color='#e53e3e', lw=1.8,
             label=r'$\Gamma^\varphi_{\theta\varphi}$')
    ax2.plot(tt[::4], [-np.sin(x) * np.cos(x) for x in tt[::4]], 'o',
             color='k', ms=4, label='numeric derivative')
    ax2.plot(tt[::4], [1 / np.tan(x) for x in tt[::4]], 's',
             color='k', ms=3.5)
    ax2.set_xlabel(r'$\theta$'); ax2.set_ylabel('Christoffel')
    ax2.set_title('(B) Analytic vs. numerical $\\Gamma$', fontsize=10)
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3); ax2.set_ylim(-1.5, 3)

    ax3 = fig.add_subplot(133)
    rad = np.linspace(0.2, 2.4, 12)
    for r_ in rad:
        ax3.plot(r_ * np.cos(u), r_ * np.sin(u), color='#cbd5e0', lw=0.7)
    for a_ in np.linspace(0, np.pi, 7):
        ax3.plot([0, 2.4 * np.cos(a_)], [0, 2.4 * np.sin(a_)],
                 color='#cbd5e0', lw=0.7)
    ax3.plot([1, 1], [0, 2], color='#38a169', lw=2.4,
             label=r'straight line $x=1$')
    ax3.scatter([1], [2], color='#e53e3e', s=35)
    ax3.set_aspect('equal'); ax3.set_xlim(0, 2.6); ax3.set_ylim(-0.2, 2.6)
    ax3.set_title('(C) Flat plane in polar coords', fontsize=10)
    ax3.legend(fontsize=8); ax3.grid(alpha=0.25)
    ax3.set_xlabel('x'); ax3.set_ylabel('y')

    plt.tight_layout()
    out = os.path.join(HERE, 'fig_00_02_riemann_geodesic.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print('图已保存：fig_00_02_riemann_geodesic.png')


if __name__ == '__main__':
    main()
