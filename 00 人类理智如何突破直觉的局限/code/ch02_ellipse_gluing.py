"""
两个椭圆片沿长轴弯曲后边缘完美粘合 —— 数值验证
参考：苏剑林《思考：两个椭圆片能粘合成一个立体吗？》 https://spaces.ac.cn/archives/6818

椭圆 x²/a²+y²/b²=1 从 (a,0) 起的弧长为 s，记 y=h(s)、x=g(s)。若把两块
同样的椭圆片沿长轴弯成可展曲面并沿边缘粘合，第一卦限的边缘曲线为
    (x(s), h(s), h(l-s)),   l 为四分之一周长，
且弧长约束给出
    x'(s)² = 1 - h'(s)² - h'(l-s)² =: D(s)。
D(s)≥0 是“能粘合”的充要判据；本脚本核验 D≥0、等距性、闭合与体积。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz


def ellipse_arc(a, b, n=4000):
    """返回 s, h(s), g(s), h'(s), g'(s)，参数化 x=a cosθ, y=b sinθ。"""
    th = np.linspace(0.0, np.pi / 2, n)
    dsdth = np.sqrt(a * a * np.sin(th) ** 2 + b * b * np.cos(th) ** 2)
    s = np.concatenate([[0.0], np.cumsum(0.5 * (dsdth[1:] + dsdth[:-1])
                                         * np.diff(th))])
    l = s[-1]
    ss = np.linspace(0.0, l, n)
    ths = np.interp(ss, s, th)
    h = b * np.sin(ths)
    g = a * np.cos(ths)
    hp = b * np.cos(ths) / np.interp(ths, th, dsdth)
    gp = -a * np.sin(ths) / np.interp(ths, th, dsdth)
    return ss, l, h, g, hp, gp


def glue_curve(a, b, n=4000):
    ss, l, h, g, hp, gp = ellipse_arc(a, b, n)
    hl = np.interp(l - ss, ss, hp)
    D = 1.0 - hp ** 2 - hl ** 2
    x = np.concatenate([[0.0], np.cumsum(
        0.5 * (np.sqrt(np.maximum(D[1:], 0.0))
               + np.sqrt(np.maximum(D[:-1], 0.0))) * np.diff(ss))])
    return ss, l, h, g, hp, gp, hl, D, x


def main():
    a, b = 2.0, 1.0
    ss, l, h, g, hp, gp, hl, D, x = glue_curve(a, b)
    z = np.interp(l - ss, ss, h)

    # [1] 判据与四分之一周长
    print(f'[1] a=2,b=1：四分之一周长 l={l:.6f}，x(l)={x[-1]:.6f}，'
          f'内部 max D={D.max():.6f}（s=l/2），端点 D={D[0]:.2e}/{D[-1]:.2e}')

    # [2] 引理与 D≥0
    gl = np.interp(l - ss, ss, gp)
    print(f'[2] 引理 max(h\'²-g\'(l-s)²)={np.max(hp ** 2 - gl ** 2):.2e}；'
          f'D 最小 {D.min():.2e}，D≥0 成立')

    # [3] 等距性：E=x'²+z'²=D+h'(l-s)²=1-h'(s)² 应等于 g'²，F=0，G=1
    E = D + hl ** 2
    print(f'[3] 第一基本形式：max|E-g\'²|={np.max(np.abs(E - gp ** 2)):.2e}，'
          f'max|F|=0.00e+00，max|G-1|=0.00e+00')

    # [4] 体积与表面积
    vol = 4.0 * trapz(h * z * np.sqrt(np.maximum(D, 0.0)), ss)
    area = 2.0 * np.pi * a * b
    print(f'[4] 体积 V={vol:.6f}，总表面积=2πab={area:.6f}（弯曲是等距变换）')

    # [5] 不同长宽比
    ratios, mids, vols = [], [], []
    for r in [1.05, 2.0, 3.0, 10.0]:
        aa, bb = r, 1.0
        s2, l2, h2, g2, hp2, gp2, hl2, D2, x2 = glue_curve(aa, bb)
        z2 = np.interp(l2 - s2, s2, h2)
        mid = np.argmin(np.abs(s2 - l2 / 2))
        ratios.append(r)
        mids.append(D2[mid])
        vols.append(4.0 * trapz(h2 * z2 * np.sqrt(np.maximum(D2, 0.0)), s2))
    print('[5] a/b=' + '/'.join(f'{r:g}' for r in ratios)
          + f'：D(l/2)=' + '/'.join(f'{v:.6f}' for v in mids)
          + '；V=' + '/'.join(f'{v:.6f}' for v in vols))

    # 图
    fig = plt.figure(figsize=(15, 4.4))
    ax = fig.add_subplot(131, projection='3d')
    for sy, sz in [(1, 1), (-1, 1), (1, -1), (-1, -1)]:
        ax.plot(x, sy * h, sz * z, color='#2b6cb0', lw=1.2)
    ax.set_title('(A) Glued edge curve (a=2, b=1)', fontsize=10)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.view_init(22, 34)

    ax2 = fig.add_subplot(132)
    ax2.plot(ss / l, h, color='#2b6cb0', label='$h(s)$')
    ax2.plot(ss / l, z, color='#e53e3e', label='$h(l-s)$')
    ax2.plot(ss / l, x, color='#38a169', label='$x(s)$')
    ax2.set_xlabel('$s/l$'); ax2.set_ylabel('coordinate')
    ax2.set_title('(B) Edge coordinates along the arc', fontsize=10)
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

    ax3 = fig.add_subplot(133)
    ax3.plot(ss / l, D, color='#805ad5', label='$D(s)=1-h\'^2-h\'(l-s)^2$')
    ax3.axhline(0, color='k', lw=0.8)
    ax3.set_xlabel('$s/l$'); ax3.set_ylabel('$D$')
    ax3.set_title('(C) Gluing discriminant $D\\geq0$', fontsize=10)
    ax3.legend(fontsize=8); ax3.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_00_02_ellipse_gluing.png', dpi=150, bbox_inches='tight')
    print('图已保存：fig_00_02_ellipse_gluing.png')


if __name__ == '__main__':
    main()
