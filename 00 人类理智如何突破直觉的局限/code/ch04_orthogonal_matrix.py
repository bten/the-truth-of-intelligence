"""
从一个单位向量到另一个单位向量的正交矩阵：三种显式构造与数值验证
参考：苏剑林《从一个单位向量变换到另一个单位向量的正交矩阵》
      https://spaces.ac.cn/archives/8453

问题：给定单位向量 a, b ∈ R^d，求正交矩阵 T 使 b = T a。

记 c = <a,b>，则 ||a-b||^2 = 2(1-c)。文中给出三个解：
1. 平面内旋转（det=+1）：
       T_rot = I + 2 b a^T - (a+b)(a+b)^T / (1+c);
2. Householder 镜面反射（对称，det=-1）：
       T_ref = I - 2 (a-b)(a-b)^T / ||a-b||^2;
3. 形式最对称的解（T_sym = -T_ref，det=(-1)^{d-1}）：
       T_sym = (a+b)(a+b)^T / (1+c) - I.
其中 2、3 同时满足 b=T a 与 a=T b（对合性）。

本脚本在多个维度上验证正交性、映射关系、行列式与特征值结构，
并画出二维情形下“旋转”与“镜面反射”的几何图像。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def t_rot(a, b):
    """平面内旋转：det=+1。"""
    d = a.size
    c = a @ b
    return np.eye(d) + 2.0 * np.outer(b, a) - np.outer(a + b, a + b) / (1.0 + c)


def t_reflect(a, b):
    """Householder 反射：对称正交，det=-1。"""
    d = a.size
    v = a - b
    return np.eye(d) - 2.0 * np.outer(v, v) / (v @ v)


def t_sym(a, b):
    """最对称的解：T_sym = -T_reflect。"""
    d = a.size
    c = a @ b
    return np.outer(a + b, a + b) / (1.0 + c) - np.eye(d)


def unit(rng, d):
    v = rng.standard_normal(d)
    return v / np.linalg.norm(v)


def main():
    rng = np.random.default_rng(8453)

    # ---------- 单个 d=5 实例的完整核验 ----------
    d = 5
    a, b = unit(rng, d), unit(rng, d)
    while abs(a @ b + 1.0) < 1e-6:          # 避开 a=-b 的退化情形
        b = unit(rng, d)
    c = a @ b
    print(f'[1] d={d}: cos(theta)=<a,b>={c:+.4f}, '
          f'||a-b||^2=2(1-c)={2 * (1 - c):.4f}')
    for name, T in [('T_rot', t_rot(a, b)), ('T_ref', t_reflect(a, b)),
                    ('T_sym', t_sym(a, b))]:
        extra = '' if name == 'T_rot' else f'||Tb-a||={np.linalg.norm(T @ b - a):.2e}, '
        print(f'    {name}: ||TT^T-I||={np.linalg.norm(T @ T.T - np.eye(d)):.2e}, '
              f'||Ta-b||={np.linalg.norm(T @ a - b):.2e}, '
              f'{extra}det={np.linalg.det(T):+.4f}')

    T2, T3 = t_reflect(a, b), t_sym(a, b)
    print(f'[2] T_ref 对称={np.allclose(T2, T2.T)}，特征值='
          f'{np.round(np.linalg.eigvalsh(T2), 3)}（一个 -1，其余 +1）')
    print(f'    T_sym 对称={np.allclose(T3, T3.T)}，特征值='
          f'{np.round(np.linalg.eigvalsh(T3), 3)}（d-1 个 -1，一个 +1）')

    # ---------- 多维度误差扫描 ----------
    dims = [2, 3, 4, 5, 8, 16, 32, 64]
    errs = {k: [] for k in ['T_rot', 'T_ref', 'T_sym']}
    for dd in dims:
        worst = {k: 0.0 for k in errs}
        for _ in range(200):
            aa, bb = unit(rng, dd), unit(rng, dd)
            if abs(aa @ bb + 1.0) < 1e-6:
                continue
            for k, T in [('T_rot', t_rot(aa, bb)),
                         ('T_ref', t_reflect(aa, bb)),
                         ('T_sym', t_sym(aa, bb))]:
                worst[k] = max(worst[k], np.linalg.norm(T @ T.T - np.eye(dd)))
        for k in errs:
            errs[k].append(worst[k])
    print(f'[3] d=64 上 200 组随机 (a,b) 的最大正交误差：'
          + '，'.join(f'{k}={errs[k][-1]:.2e}' for k in errs))

    # ---------- 图 ----------
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.9))

    for k, color in zip(['T_rot', 'T_ref', 'T_sym'],
                        ['#2b6cb0', '#e53e3e', '#48bb78']):
        ax.semilogy(dims, np.maximum(errs[k], 1e-17), 'o-', color=color,
                    lw=1.6, label='$\\|TT^\\top-I\\|_F$, ' + k)
    ax.set(xlabel='dimension $d$', ylabel='max orthogonality error',
           title='(A) All three constructions are orthogonal')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    # 二维几何：旋转 vs 镜面反射
    th_a, th_b = np.deg2rad(30.0), np.deg2rad(110.0)
    a2 = np.array([np.cos(th_a), np.sin(th_a)])
    b2 = np.array([np.cos(th_b), np.sin(th_b)])
    t = np.linspace(0, 2 * np.pi, 400)
    ax2.plot(np.cos(t), np.sin(t), color='#a0aec0', lw=1.0)
    # 镜面：与 a-b 垂直的过原点直线（a、b 连线的中垂线）
    v = a2 - b2
    w = np.array([-v[1], v[0]])
    w /= np.linalg.norm(w)
    ax2.plot([-w[0], w[0]], [-w[1], w[1]], 'k--', lw=1.2,
             label='mirror (normal $a-b$)')
    # 旋转弧
    arc = np.linspace(th_a, th_b, 80)
    ax2.plot(np.cos(arc) * 0.45, np.sin(arc) * 0.45, color='#2b6cb0', lw=1.4)
    for vec, name, color in [(a2, '$a$', '#2b6cb0'), (b2, '$b$', '#e53e3e')]:
        ax2.annotate('', xy=vec, xytext=(0, 0),
                     arrowprops=dict(arrowstyle='->', color=color, lw=2))
        ax2.text(*(1.08 * vec), name, color=color, fontsize=13, ha='center')
    ax2.annotate(f'$\\theta={np.rad2deg(th_b - th_a):.0f}^\\circ$',
                 xy=(0.52 * np.cos(0.5 * (th_a + th_b)),
                     0.52 * np.sin(0.5 * (th_a + th_b))),
                 fontsize=10)
    ax2.set(xlim=(-1.25, 1.25), ylim=(-1.25, 1.25), aspect='equal',
            xlabel='$x_1$', ylabel='$x_2$',
            title='(B) Rotation (arc) vs. reflection (mirror)')
    ax2.legend(fontsize=8, loc='lower left')
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_00_04_orthogonal_matrix.png', dpi=150, bbox_inches='tight')
    print('[4] 图已保存：fig_00_04_orthogonal_matrix.png')


if __name__ == '__main__':
    main()
