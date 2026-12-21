"""
黎曼曲率：交换子、对称性与独立分量计数 —— 数值验证
参考：苏剑林《理解黎曼几何》5~6
  5. 黎曼曲率              https://spaces.ac.cn/archives/4014
  6. 曲率的计数与计算(Python) https://spaces.ac.cn/archives/4026

核心事实：绕无穷小闭合回路平行移动一周，向量改变
    ΔA^μ = -R^μ_{αβγ} A^α dx^β δx^γ，
曲率张量因此定义为
    R^μ_{αβγ} = ∂_β Γ^μ_{αγ} - ∂_γ Γ^μ_{αβ}
                + Γ^μ_{νβ} Γ^ν_{αγ} - Γ^μ_{νγ} Γ^ν_{αβ}。
完全协变形式满足两对反对称、成对交换对称与第一 Bianchi 恒等式，
独立分量只有 n²(n²-1)/12 个；球面上 R_{θφθφ}=r²sin²θ，K=1/r²。
本脚本用复步长微分核验：对称性、两条 Bianchi 恒等式、球面曲率、
独立分量计数，以及绕纬度圈平行移动的和乐（holonomy）。
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


def cmatrix(fun, x, h=1e-25):
    """复步长微分：out[i] = ∂fun/∂x_i，精度接近机器精度（只用于度规）。"""
    x = np.asarray(x, dtype=float)
    n = x.size
    out = np.empty((n,) + np.shape(fun(x)))
    for i in range(n):
        xc = x.astype(complex)
        xc[i] += 1j * h
        out[i] = np.imag(fun(xc)) / h
    return out


def metric3(x):
    """三维测试度规 g_ij = δ_ij + 0.25 cos(x_i + x_j)，处处正定。"""
    xi, xj = x[:, None], x[None, :]
    return np.eye(len(x)) + 0.25 * np.cos(xi + xj)


def metric_sphere(r):
    """半径 r 的球面度规 factory（坐标 θ, φ）。"""
    def g(x):
        th = x[0]
        return np.array([[r * r, 0.0], [0.0, r * r * np.sin(th) ** 2]])
    return g


def christoffel(metric, x):
    """由度规的一阶导数（复步长）计算 Γ^a_{bc}。"""
    x = np.asarray(x, dtype=float)
    n = x.size
    g = metric(x)
    ginv = np.linalg.inv(g)
    dg = np.transpose(cmatrix(metric, x), (1, 0, 2))   # dg[s,b,c] = ∂_b g_{sc}
    G = np.zeros((n, n, n))
    for a in range(n):
        for b in range(n):
            for c in range(n):
                G[a, b, c] = 0.5 * sum(
                    ginv[a, s] * (dg[s, b, c] + dg[s, c, b] - dg[b, s, c])
                    for s in range(n))
    return G


def d_christoffel(metric, x, h=1e-5):
    """Γ 对坐标的导数（中心差分）。"""
    x = np.asarray(x, dtype=float)
    n = x.size
    out = np.empty((n,) + (n, n, n))
    for m in range(n):
        xp, xm = x.copy(), x.copy()
        xp[m] += h
        xm[m] -= h
        out[m] = (christoffel(metric, xp) - christoffel(metric, xm)) / (2 * h)
    return out


def riemann_down(metric, x):
    """由 Γ 及其一阶导数计算完全协变的曲率张量 R_{abcd}。"""
    x = np.asarray(x, dtype=float)
    n = x.size
    G = christoffel(metric, x)
    dG = d_christoffel(metric, x)      # dG[m,a,n,b]=∂_m Γ^a_{nb}
    g = metric(x)
    Rup = np.zeros((n, n, n, n))
    for a in range(n):
        for b in range(n):
            for m in range(n):
                for nu in range(n):
                    val = dG[m, a, nu, b] - dG[nu, a, m, b]
                    for s in range(n):
                        val += G[a, m, s] * G[s, nu, b] - G[a, nu, s] * G[s, m, b]
                    Rup[a, b, m, nu] = val
    return np.einsum('as,sbmn->abmn', g, Rup)


def check_symmetries(R):
    n = R.shape[0]
    e1 = np.max(np.abs(R + np.transpose(R, (0, 1, 3, 2))))
    e2 = np.max(np.abs(R + np.transpose(R, (1, 0, 2, 3))))
    e3 = np.max(np.abs(R - np.transpose(R, (2, 3, 0, 1))))
    e4 = np.max(np.abs(R + np.transpose(R, (0, 2, 3, 1)) +
                      np.transpose(R, (0, 3, 1, 2))))
    return e1, e2, e3, e4


def bianchi2(metric, x, h=1e-4):
    """第二 Bianchi 恒等式 ∇_e R_{abcd} + ∇_c R_{abde} + ∇_d R_{abec} = 0 的残差。"""
    x = np.asarray(x, dtype=float)
    n = x.size
    G = christoffel(metric, x)
    dR = np.empty((n, n, n, n, n))
    for e in range(n):
        xp, xm = x.copy(), x.copy()
        xp[e] += h
        xm[e] -= h
        dR[e] = (riemann_down(metric, xp) - riemann_down(metric, xm)) / (2 * h)
    R = riemann_down(metric, x)
    grad = np.zeros((n, n, n, n, n))       # grad[e,a,b,c,d]
    for e in range(n):
        for a in range(n):
            for b in range(n):
                for c in range(n):
                    for d in range(n):
                        v = dR[e, a, b, c, d]
                        for s in range(n):
                            v -= (G[s, e, a] * R[s, b, c, d] +
                                  G[s, e, b] * R[a, s, c, d] +
                                  G[s, e, c] * R[a, b, s, d] +
                                  G[s, e, d] * R[a, b, c, s])
                        grad[e, a, b, c, d] = v
    res = 0.0
    for a in range(n):
        for b in range(n):
            for c in range(n):
                for d in range(n):
                    for e in range(n):
                        res = max(res, abs(grad[e, a, b, c, d] +
                                           grad[c, a, b, d, e] +
                                           grad[d, a, b, e, c]))
    return res


def count_independent(n):
    """把四条代数约束写成线性方程组，用秩反推独立分量数。"""
    N = n ** 4
    idx = lambda a, b, c, d: ((a * n + b) * n + c) * n + d
    rows = []
    for a in range(n):
        for b in range(n):
            for c in range(n):
                for d in range(n):
                    r = np.zeros(N); r[idx(a, b, c, d)] = 1; r[idx(b, a, c, d)] = 1
                    rows.append(r)
                    r = np.zeros(N); r[idx(a, b, c, d)] = 1; r[idx(a, b, d, c)] = 1
                    rows.append(r)
                    if (a, b) != (c, d):
                        r = np.zeros(N); r[idx(a, b, c, d)] = 1; r[idx(c, d, a, b)] = -1
                        rows.append(r)
                    if len({b, c, d}) == 3:
                        r = np.zeros(N)
                        r[idx(a, b, c, d)] = 1
                        r[idx(a, c, d, b)] = 1
                        r[idx(a, d, b, c)] = 1
                        rows.append(r)
    return N - np.linalg.matrix_rank(np.array(rows))


def holonomy(theta0, m=20000):
    """沿纬度圈 θ=θ0 平行移动一个向量，返回绕一圈的转角。"""
    ph = np.linspace(0, 2 * np.pi, m + 1)
    A = np.array([1.0, 0.0])                             # 初始单位切向量
    # dA^θ/dφ = sinθcosθ A^φ,  dA^φ/dφ = -cotθ A^θ
    st, ct = np.sin(theta0), np.cos(theta0)

    def f(A):
        return np.array([st * ct * A[1], -ct / st * A[0]])

    hh = ph[1] - ph[0]
    for i in range(m):
        k1 = f(A); k2 = f(A + hh / 2 * k1)
        k3 = f(A + hh / 2 * k2); k4 = f(A + hh * k3)
        A = A + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    # 初末向量都在同一点，用球面度量算夹角
    g = np.diag([1.0, st * st])
    A0 = np.array([1.0, 0.0])
    cosang = (A0 @ g @ A) / np.sqrt((A0 @ g @ A0) * (A @ g @ A))
    return np.arccos(np.clip(cosang, -1, 1))


def main():
    rng = np.random.default_rng(7)
    x0 = np.array([0.3, -0.7, 1.1])
    R = riemann_down(metric3, x0)
    e1, e2, e3, e4 = check_symmetries(R)
    print(f'[1] 三维测试度规 g_ij=δ_ij+0.25cos(x_i+x_j) 于 x=(0.3,-0.7,1.1)：'
          f'max|R_abcd+R_abdc|={e1:.2e}，max|R_abcd+R_bacd|={e2:.2e}，'
          f'max|R_abcd-R_cdab|={e3:.2e}，第一 Bianchi 残差={e4:.2e}')

    res2 = bianchi2(metric3, x0)
    print(f'[2] 第二 Bianchi 恒等式 ∇_eR_abcd+∇_cR_abde+∇_dR_abec 的最大残差 {res2:.2e}')

    # [3] 球面曲率：R_{θφθφ}=r²sin²θ，K=1/r²，Ricci 标量=2/r²
    lines = []
    for r in (1.0, 2.0, 3.0):
        Rs = riemann_down(metric_sphere(r), np.array([0.7, 0.3]))
        g = metric_sphere(r)(np.array([0.7, 0.3]))
        K = Rs[0, 1, 0, 1] / np.linalg.det(g)
        ricci = np.einsum('ac,abcd->bd', np.linalg.inv(g), Rs)
        scal = np.einsum('bd,bd->', np.linalg.inv(g), ricci)
        lines.append(f'r={r:.0f}: K={K:.6f}(1/r²={1 / r ** 2:.6f}), '
                     f'R={scal:.6f}(2/r²={2 / r ** 2:.6f}), '
                     f'|R_{{θφθφ}}-r²sin²θ|={abs(Rs[0, 1, 0, 1] - r * r * np.sin(0.7) ** 2):.1e}')
    print('[3] 球面曲率：' + '；'.join(lines))

    # [4] 独立分量：秩计数 vs 公式 n²(n²-1)/12
    counts = []
    for n in (2, 3, 4, 5):
        got = count_independent(n)
        formula = n * n * (n * n - 1) // 12
        counts.append((n, got, formula))
    txt = '，'.join(f'n={n}: {g}（公式 {f}）' for n, g, f in counts)
    print(f'[4] 独立分量计数：{txt}；n=6 公式给出 105，n=4 的 n⁴=256 个分量只剩 20 个')

    # [5] 和乐：绕纬度圈平行移动的转角 = 包围面积 = 2π(1-cosθ0)
    txt = []
    for th in (0.3, 0.6, 1.0):
        ang = holonomy(th)
        area = 2 * np.pi * (1 - np.cos(th))
        txt.append(f'θ={th}: 转角={ang:.6f}, 面积={area:.6f}, 比值={ang / area:.6f}')
    print('[5] 和乐与高斯曲率：' + '；'.join(txt))

    # ---------------- 图 ----------------
    fig = plt.figure(figsize=(15.5, 4.6))

    ax = fig.add_subplot(131)
    ns = np.arange(2, 9)
    ax.plot(ns, ns ** 2 * (ns ** 2 - 1) / 12, 'o-', color='#2b6cb0',
            label=r'$n^2(n^2-1)/12$')
    bn = [c[0] for c in counts]; bv = [c[1] for c in counts]
    ax.bar(bn, bv, width=0.45, color='#e53e3e', alpha=0.45,
           label='rank counting')
    ax.set_xlabel('dimension $n$'); ax.set_ylabel('independent components')
    ax.set_title('(A) Counting curvature components', fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax2 = fig.add_subplot(132)
    ths = np.linspace(0.25, 2.9, 40)
    for r, col in zip((1.0, 2.0, 3.0), ('#2b6cb0', '#e53e3e', '#38a169')):
        ks = [riemann_down(metric_sphere(r), np.array([t, 0.0]))[0, 1, 0, 1] /
              (r * r * np.sin(t) ** 2) for t in ths]
        ax2.plot(ths, ks, 'o', ms=4, color=col, label=f'$r={r:.0f}$')
    ax2.set_xlabel(r'$\theta$'); ax2.set_ylabel('$K=R_{\\theta\\varphi\\theta\\varphi}/\\det g$')
    ax2.set_title('(B) Sphere: $K=1/r^2$ everywhere', fontsize=10)
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3); ax2.set_ylim(0, 1.15)

    ax3 = fig.add_subplot(133)
    ths = np.linspace(0.05, 1.4, 60)
    ang = [holonomy(t, m=20000) for t in ths]
    area = 2 * np.pi * (1 - np.cos(ths))
    ax3.plot(area, ang, 'o', ms=3.5, color='#805ad5', label='parallel transport')
    ax3.plot(area, area, 'k--', lw=1.2, label='identity $y=$ area')
    ax3.set_xlabel('enclosed area $2\\pi(1-\\cos\\theta_0)$')
    ax3.set_ylabel('holonomy angle')
    ax3.set_title('(C) Holonomy = enclosed curvature', fontsize=10)
    ax3.legend(fontsize=8); ax3.grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(HERE, 'fig_00_02_riemann_curvature.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print('图已保存：fig_00_02_riemann_curvature.png')


if __name__ == '__main__':
    main()
