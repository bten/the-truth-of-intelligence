"""
旋转绳子的平衡曲线（跳绳 / 悬链线 / 椭圆积分） —— 数值验证
参考：苏剑林《你跳绳的时候，想过绳子的形状曲线是怎样的吗？》 https://spaces.ac.cn/archives/6784

均匀绳以角速度 ω 旋转、受重力 g，平面平衡曲线由变分
    S = ∫ (½ω²x² - g y) ds,   ds² = dx² + dy²
给出。记 φ=½ω²x²-gy，欧拉-拉格朗日方程的一次积分为
    φ y' = C1 - g s,   x' = ±√(1-y'²)。
ω=0 时退化为悬链线 y=a cosh((x-b)/a)；g=0（跳绳）时退化为椭圆积分
    y = ∫ dx/√(β²x⁴-1)；一般情形没有初等解，只能数值积分。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz


def integrate(omega, g, C1, x0, y0, s_end, h=1e-4, sign_x=1.0):
    """用 RK4 积分 x'=sign_x√(1-G²), y'=G, G=(C1-g s)/φ。"""
    n = int(round(s_end / h))
    xs, ys = np.empty(n + 1), np.empty(n + 1)
    xs[0], ys[0] = x0, y0

    def rhs(s, x, y):
        phi = 0.5 * omega * omega * x * x - g * y
        G = (C1 - g * s) / phi
        G = min(1.0, max(-1.0, G))
        return sign_x * np.sqrt(max(0.0, 1.0 - G * G)), G

    s = 0.0
    for i in range(n):
        k1x, k1y = rhs(s, xs[i], ys[i])
        k2x, k2y = rhs(s + h / 2, xs[i] + h * k1x / 2, ys[i] + h * k1y / 2)
        k3x, k3y = rhs(s + h / 2, xs[i] + h * k2x / 2, ys[i] + h * k2y / 2)
        k4x, k4y = rhs(s + h, xs[i] + h * k3x, ys[i] + h * k3y)
        xs[i + 1] = xs[i] + h * (k1x + 2 * k2x + 2 * k3x + k4x) / 6
        ys[i + 1] = ys[i] + h * (k1y + 2 * k2y + 2 * k3y + k4y) / 6
        s += h
    return np.linspace(0.0, s_end, n + 1), xs, ys


def skip_integral(x, x0=1.0):
    t = np.linspace(x0, x, 40001)
    return trapz(1.0 / np.sqrt(4.0 * t ** 4 - 1.0), t)


def main():
    # [1] 悬链线极限 ω=0：数值解 vs y=√(1+s²), x=-asinh(s)
    s1, x1, y1 = integrate(0.0, 1.0, 0.0, 0.0, 1.0, 2.0, sign_x=-1.0)
    print(f'[1] 悬链线：max|y-√(1+s²)|={np.max(np.abs(y1 - np.sqrt(1 + s1 ** 2))):.2e}，'
          f'max|x+asinh(s)|={np.max(np.abs(x1 + np.arcsinh(s1))):.2e}')

    # [2] 跳绳极限 g=0：数值解 vs 椭圆积分
    s2, x2, y2 = integrate(2.0, 0.0, 1.0, 1.0, 0.0, 1.5, sign_x=1.0)
    idx = np.arange(0, len(x2), 500)
    ya = np.array([skip_integral(xx) for xx in x2[idx]])
    print(f'[2] 跳绳：终点 x={x2[-1]:.6f}, y={y2[-1]:.6f}；'
          f'与 ∫dx/√(4x⁴-1) 的最大偏差 {np.max(np.abs(y2[idx] - ya)):.2e}')

    # [3] 一般情形 ω=2,g=3：首次积分残差与 φ 最小值
    s3, x3, y3 = integrate(2.0, 3.0, 0.0, 1.0, 0.0, 0.5, sign_x=-1.0)
    phi = 0.5 * 4.0 * x3 ** 2 - 3.0 * y3
    G = (0.0 - 3.0 * s3) / phi
    resid = np.max(np.abs(phi * G + 3.0 * s3))
    print(f'[3] 一般情形：s=0.5 时 (x,y)=({x3[-1]:.6f},{y3[-1]:.6f})，'
          f'max|φy\'+gs|={resid:.2e}，min φ={phi.min():.6f}')

    # [4] 两个极限的起点曲率
    # 悬链线 y=cosh x 在 x=0 的曲率 = 1；跳绳曲线 y'(1)=1/√3，y''(1)=-8/3^{3/2}
    yp = 1.0 / np.sqrt(3.0)
    ypp = -8.0 / (3.0 ** 1.5)
    kappa_skip = abs(ypp) / (1.0 + yp * yp) ** 1.5
    print(f'[4] 起点曲率：悬链线 κ=1.000000，跳绳曲线 κ={kappa_skip:.6f}（半径 1）')

    # 图
    fig = plt.figure(figsize=(15, 4.4))
    ax = fig.add_subplot(131)
    ax.plot(x1, y1, color='#2b6cb0', lw=2, label='RK4')
    ax.plot(-np.arcsinh(s1), np.sqrt(1 + s1 ** 2), 'k--', lw=1,
            label='$y=\\cosh x$')
    ax.set_xlabel('$x$'); ax.set_ylabel('$y$')
    ax.set_title('(A) $\\omega=0$: catenary', fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax2 = fig.add_subplot(132)
    ax2.plot(x2, y2, color='#e53e3e', lw=2, label='RK4')
    ax2.plot(x2[idx], ya, 'k--', lw=1, label='$\\int dx/\\sqrt{4x^4-1}$')
    ax2.set_xlabel('$x$'); ax2.set_ylabel('$y$')
    ax2.set_title('(B) $g=0$: skipping rope', fontsize=10)
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

    ax3 = fig.add_subplot(133)
    ax3.plot(x3, y3, color='#38a169', lw=2)
    ax3.set_xlabel('$x$'); ax3.set_ylabel('$y$')
    ax3.set_title('(C) $\\omega=2, g=3$: numerical', fontsize=10)
    ax3.grid(alpha=0.3)
    ax4 = ax3.twinx()
    ax4.plot(s3, phi, color='#805ad5', lw=1, ls='--', label='$\\phi(s)$')
    ax4.set_ylabel('$\\phi$', color='#805ad5')
    ax4.legend(fontsize=8, loc='upper right')

    plt.tight_layout()
    plt.savefig('fig_00_02_rope_curve.png', dpi=150, bbox_inches='tight')
    print('图已保存：fig_00_02_rope_curve.png')


if __name__ == '__main__':
    main()
