"""
高斯-博内公式与力学几何化 —— 数值验证
参考：苏剑林《理解黎曼几何》7~8
  7. 高斯-博内公式      https://spaces.ac.cn/archives/4033
  8. 处处皆几何(力学几何化) https://spaces.ac.cn/archives/4046

核心事实一：向量绕闭合曲面片平行移动一周的转角等于曲率面积分，
    Δθ = ∫_D K dA，
拼起来就是高斯-博内公式 ∫_D K dA = 2πχ(D)（闭曲面 χ 为欧拉示性数）。
核心事实二：保守系统的作用量
    S = ∫ [½ g_{μν} ẋ^μ ẋ^ν - U(x)] dt
在能量 E 下的轨道形状，等价于黎曼度量
    ds² = [E - U(x)] g_{μν} dx^μ dx^ν
的测地线（雅可比 1837）。
本脚本核验：球面/环面的 ∫K dA、球面三角形的角盈、力学轨线与测地线的重合、
以及作用量在真实轨道处取极小（扰动增量按 ε² 增长）。
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm

HERE = os.path.dirname(os.path.abspath(__file__))
trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz


def unit(v):
    return v / np.linalg.norm(v)


def sph(theta, phi):
    return np.array([np.sin(theta) * np.cos(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(theta)])


def sphere_total_curvature(r, n=20001):
    """∫_{S²} K dA，K=1/r²。"""
    th = np.linspace(0, np.pi, n)
    dA = r ** 2 * np.sin(th) * 2 * np.pi
    return trapz((1.0 / r ** 2) * dA, th)


def torus_total_curvature(R, r, n=2001):
    """∫_{T²} K dA，环面 K=cosθ/[r(R+r cosθ)]，dA=r(R+r cosθ)dθdφ。"""
    th = np.linspace(0, 2 * np.pi, n)
    ph = np.linspace(0, 2 * np.pi, n)
    TH = th[:, None]
    K = np.cos(TH) / (r * (R + r * np.cos(TH)))
    dA = r * (R + r * np.cos(TH))
    inner = trapz(K * dA * np.ones_like(ph), ph, axis=1)
    return trapz(inner, th)


def triangle_angles_and_area(A, B, C):
    """球面三角形三个内角与面积（Van Oosterom–Strackee 公式）。"""
    def ang(P, Q, R):
        n1, n2 = np.cross(P, Q), np.cross(P, R)
        return np.arccos(np.clip(n1 @ n2 / np.linalg.norm(n1) /
                                 np.linalg.norm(n2), -1, 1))
    angs = [ang(A, B, C), ang(B, C, A), ang(C, A, B)]
    area = 2 * np.arctan2(abs(np.linalg.det(np.array([A, B, C]))),
                          1 + A @ B + B @ C + C @ A)
    return np.array(angs), area


def mechanics_geodesic():
    """U=½(x²+y²)、E=0.625 的力学轨道与 ds²=(E-U)(dx²+dy²) 的测地线对比。"""
    E = 0.625

    def f(x, y):
        return E - 0.5 * (x * x + y * y)

    def mech(t):
        return np.cos(t), 0.5 * np.sin(t)

    def rhs(y):
        x, yy, vx, vy = y
        ff = f(x, yy)
        fx, fy = -x, -yy
        ax = -(fx / (2 * ff)) * (vx * vx - vy * vy) - (fy / ff) * vx * vy
        ay = (fy / (2 * ff)) * (vx * vx - vy * vy) - (fx / ff) * vx * vy
        return np.array([vx, vy, ax, ay])

    # 时间区间 0..2π 上的弧长总量：ds = √2 f dt
    tt = np.linspace(0, 2 * np.pi, 40001)
    gt = np.sqrt(2) * f(np.cos(tt), 0.5 * np.sin(tt))
    s_t = np.concatenate([[0.0], np.cumsum(
        0.5 * (gt[1:] + gt[:-1]) * np.diff(tt))])
    s_end = s_t[-1]

    h = s_end / int(round(s_end / 2e-4))   # 让步数整除弧长，末点精确落在 s_end
    n = int(round(s_end / h))
    Y = np.empty((n + 1, 4))
    sp = 1.0 / np.sqrt(f(1.0, 0.0))
    Y[0] = [1.0, 0.0, 0.0, sp]          # 单位切向量指向 +y
    for i in range(n):
        y = Y[i]
        k1 = rhs(y); k2 = rhs(y + h / 2 * k1)
        k3 = rhs(y + h / 2 * k2); k4 = rhs(y + h * k3)
        Y[i + 1] = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    s = np.linspace(0, s_end, n + 1)

    xg = np.interp(s_t, s, Y[:, 0])
    yg = np.interp(s_t, s, Y[:, 1])
    xm, ym = mech(tt[1:])
    dev = np.hypot(xg[1:] - xm, yg[1:] - ym).max()
    speed2 = Y[:, 2] ** 2 + Y[:, 3] ** 2
    unit_err = np.max(np.abs(f(Y[:, 0], Y[:, 1]) * speed2 - 1.0))
    return Y, s, dev, unit_err


def action(eps, T=2 * np.pi, n=40001):
    """调和势下轨道的作量，扰动 δx=δy=ε sin(2t) 保持端点不动。"""
    t = np.linspace(0, T, n)
    x = np.cos(t) + eps * np.sin(2 * t)
    y = 0.5 * np.sin(t) + eps * np.sin(2 * t)
    vx = -np.sin(t) + 2 * eps * np.cos(2 * t)
    vy = 0.5 * np.cos(t) + 2 * eps * np.cos(2 * t)
    U = 0.5 * (x * x + y * y)
    return trapz(0.5 * (vx * vx + vy * vy) - U, t)


def main():
    # [1] 球面与环面的总曲率
    vals = [sphere_total_curvature(r) for r in (1.0, 2.0, 3.0)]
    print(f'[1] 球面 ∫K dA：r=1,2,3 时 {vals[0]:.9f}, {vals[1]:.9f}, {vals[2]:.9f}；'
          f'与 4π=2πχ (χ=2) 的最大偏差 {max(abs(v - 4 * np.pi) for v in vals):.2e}')

    # [2] 环面 χ=0
    val_t = torus_total_curvature(2.0, 1.0)
    print(f'[2] 环面（R=2, r=1）∫K dA={val_t:.3e}，与 2πχ=0（χ=0）的偏差 '
          f'{abs(val_t):.2e}——正负曲率精确抵消')

    # [3] 球面三角形：角盈 = 面积
    A, B, C = sph(0.5, 0.0), sph(1.0, 2.0), sph(1.4, 4.0)
    angs, area = triangle_angles_and_area(A, B, C)
    excess = angs.sum() - np.pi
    print(f'[3] 球面三角形：内角 {angs[0]:.6f}/{angs[1]:.6f}/{angs[2]:.6f}，'
          f'角盈 Σα-π={excess:.9f}，面积={area:.9f}，差={abs(excess - area):.2e}')

    # [4] 力学几何化：时间参数下的轨道 vs 度规测地线
    Y, s, dev, unit_err = mechanics_geodesic()
    print(f'[4] 力学轨道 vs 测地线：E=0.625、U=½(x²+y²)，2π 时间跨度上最大偏差 '
          f'{dev:.2e}；测地线单位速度残差 max|(E-U)|x\'|²-1|={unit_err:.2e}')

    # [5] 作用量在真实轨道处取极小
    S0 = action(0.0)
    ratios = []
    for eps in (0.2, 0.1, 0.05):
        dS = action(eps) - S0
        ratios.append(dS / eps ** 2)
    print(f'[5] 作用量：真实轨道 S0={S0:.9f}；ε=0.2,0.1,0.05 时 ΔS={action(0.2) - S0:.6e},'
          f' {action(0.1) - S0:.6e}, {action(0.05) - S0:.6e}；ΔS/ε² 之比 '
          f'{ratios[0]:.6f}/{ratios[1]:.6f}/{ratios[2]:.6f}')

    # ---------------- 图 ----------------
    fig = plt.figure(figsize=(15.5, 4.8))

    # (A) 球面三角形
    ax = fig.add_subplot(131, projection='3d')
    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 26)
    ax.plot_surface(np.outer(np.cos(u), np.sin(v)),
                    np.outer(np.sin(u), np.sin(v)),
                    np.outer(np.ones_like(u), np.cos(v)),
                    color='#cbd5e0', alpha=0.22, linewidth=0)
    for P, Q in ((A, B), (B, C), (C, A)):
        tt = np.linspace(0, 1, 120)
        arc = np.array([unit((1 - t) * P + t * Q) for t in tt])
        ax.plot(arc[:, 0], arc[:, 1], arc[:, 2], 'k', lw=2)
    ax.scatter(*A, color='#e53e3e', s=40)
    ax.scatter(*B, color='#e53e3e', s=40)
    ax.scatter(*C, color='#e53e3e', s=40)
    ax.set_title('(A) Spherical triangle: angles = $\\pi$ + area', fontsize=9.5)
    ax.view_init(24, 40)
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')

    # (B) 环面曲率分布
    ax2 = fig.add_subplot(132, projection='3d')
    R, r = 2.0, 1.0
    u = np.linspace(0, 2 * np.pi, 120)
    v = np.linspace(0, 2 * np.pi, 180)
    U, V = np.meshgrid(u, v, indexing='ij')
    X = (R + r * np.cos(U)) * np.cos(V)
    Yg = (R + r * np.cos(U)) * np.sin(V)
    Z = r * np.sin(U)
    Kt = np.cos(U) / (r * (R + r * np.cos(U)))
    norm = (Kt - Kt.min()) / (Kt.max() - Kt.min())
    ax2.plot_surface(X, Yg, Z, facecolors=cm.coolwarm(norm), linewidth=0,
                     antialiased=False, shade=False)
    ax2.set_title('(B) Torus: $\\int K\\,dA = 0$', fontsize=9.5)
    ax2.view_init(28, 32)
    mappable = cm.ScalarMappable(cmap=cm.coolwarm)
    mappable.set_array(Kt)
    fig.colorbar(mappable, ax=ax2, shrink=0.55, pad=0.08, label='K')

    # (C) 力学轨道 + 作用量极小
    ax3 = fig.add_subplot(133)
    ax3.plot(Y[:, 0], Y[:, 1], 'k--', lw=1.2, label='geodesic of $(E-U)\\,d\\ell^2$')
    tt = np.linspace(0, 2 * np.pi, 400)
    ax3.plot(np.cos(tt), 0.5 * np.sin(tt), color='#e53e3e', lw=2,
             label='mechanical orbit')
    ax3.set_aspect('equal')
    ax3.set_title('(C) Mechanics = geodesics; action minimized', fontsize=9.5)
    ax3.legend(fontsize=7.5, loc='upper right'); ax3.grid(alpha=0.3)
    ax3.set_xlabel('x'); ax3.set_ylabel('y')
    ins = ax3.inset_axes([0.10, 0.12, 0.38, 0.34])
    ee = np.array([0.4, 0.2, 0.1, 0.05, 0.025])
    dS = np.array([action(e) - S0 for e in ee])
    ins.loglog(ee, dS, 'o-', ms=3, color='#805ad5')
    ins.loglog(ee, ratios[1] * ee ** 2, 'k--', lw=1, label=r'$\propto\varepsilon^2$')
    ins.set_xlabel(r'$\varepsilon$', fontsize=7); ins.set_ylabel(r'$\Delta S$', fontsize=7)
    ins.tick_params(labelsize=6); ins.legend(fontsize=6)

    plt.tight_layout()
    out = os.path.join(HERE, 'fig_00_02_gauss_bonnet.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print('图已保存：fig_00_02_gauss_bonnet.png')


if __name__ == '__main__':
    main()
