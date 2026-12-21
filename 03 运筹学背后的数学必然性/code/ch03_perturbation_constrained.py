"""
通过微扰分析求解等式约束优化：投影梯度与拉格朗日乘子的等价性 —— 数值验证

参考：苏剑林《通过微扰分析求解等式约束优化问题》
      https://spaces.ac.cn/archives/11928

核心结论：
1. 对 min f(x) s.t. g(x)=0（g: R^d -> R^k），一阶微扰要求 J δx=0，
   其通解为 δx=(I-J†J)δz。由 δz 任意得驻点条件
       (I - J†J) ∇f(x) = 0,
   左端即 f 在流形 g(x)=0 上的投影梯度（黎曼梯度）。

2. 与拉格朗日乘子法等价：∇f - J^T c = 0，其中 c=(J^T)†∇f；
   代入即得 (I-J†J)∇f=0。两种写法给出同一组条件。

3. 球面约束 ||x||=1：J=x^T、J†=x，投影梯度为
       ∇f - x(x^T∇f)，即梯度在切空间上的正交投影。

4. Stiefel 流形 X^T X=I_m：投影梯度为
       G - X[X^T G]_sym,
   驻点条件等价于 X^T G 本身对称。

5. 二阶条件：最小值的必要条件是投影 Hessian
       (I-J†J) H[(J^T)†∇f] (I-J†J)
   半正定（H[c]=∇²(f-c^T g)）。

本脚本验证：投影算子性质、驻点条件与拉格朗日乘子的数值等价、球面与
Stiefel 流形的投影梯度、二阶条件，以及投影梯度下降的收敛行为。
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun',
                 'Noto Sans CJK SC', 'Source Han Sans SC', 'WenQuanYi Micro Hei']:
        try:
            fp = fm.FontProperties(family=name)
            actual = fm.findfont(fp)
            if actual and os.path.exists(actual):
                print(f"成功加载中文字体: {name}")
                return fp
        except Exception:
            continue
    if os.name == 'nt':
        for path in ['C:/Windows/Fonts/simhei.ttf',
                     'C:/Windows/Fonts/msyh.ttc',
                     'C:/Windows/Fonts/simsun.ttc']:
            if os.path.exists(path):
                return fm.FontProperties(fname=path)
    print("警告：未找到中文字体")
    return fm.FontProperties(family='DejaVu Sans')


chinese_font = get_chinese_font()
plt.rcParams['font.sans-serif'] = [chinese_font.get_name(), 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'

RNG = np.random.default_rng(29)


def projector(J):
    """P = I - J†J，J 满行秩"""
    d = J.shape[1]
    return np.eye(d) - J.T @ np.linalg.solve(J @ J.T, J)


# ============================================================
# 1. 投影算子性质
# ============================================================
def verify_projector(d=6, k=3):
    J = RNG.standard_normal((k, d))
    P = projector(J)
    print(f"[1] 投影算子：||P²-P||={np.linalg.norm(P @ P - P):.2e}，"
          f"||P-P^T||={np.linalg.norm(P - P.T):.2e}，"
          f"||PJ^T||={np.linalg.norm(P @ J.T):.2e}")
    return J, P


# ============================================================
# 2. 驻点条件与拉格朗日乘子等价
# ============================================================
def verify_equivalence(d=6, k=3, trials=500):
    diffs = []
    for _ in range(trials):
        J = RNG.standard_normal((k, d))
        P = projector(J)
        g = RNG.standard_normal(d)
        r_proj = np.linalg.norm(P @ g)
        c, *_ = np.linalg.lstsq(J.T, g, rcond=None)
        r_lagr = np.linalg.norm(g - J.T @ c)
        diffs.append(abs(r_proj - r_lagr))
    print(f"[2] 投影梯度 vs 拉格朗日：500 组中最大 residual 差 "
          f"{max(diffs):.2e}（两者恒等）")

    # 可行驻点：g 在 J 的行空间内 ⇒ 两个 residual 都为 0
    J = RNG.standard_normal((k, d))
    P = projector(J)
    c0 = RNG.standard_normal(k)
    g = J.T @ c0
    print(f"    行空间内梯度：||P g||={np.linalg.norm(P @ g):.2e}，"
          f"||g-J^T c||={np.linalg.norm(g - J.T @ c0):.2e}")


# ============================================================
# 3. 球面约束：投影梯度与投影梯度下降
# ============================================================
def sphere_example():
    A = np.diag([1.0, 3.0])
    b = np.array([1.2, 0.1])

    def f(x):
        return 0.5 * x @ A @ x - b @ x

    def grad(x):
        return A @ x - b

    theta = 0.6
    x = np.array([np.cos(theta), np.sin(theta)])
    g = grad(x)
    pg = g - x * (x @ g)
    print(f"\n[3] 球面约束：x^T(投影梯度)={x @ pg:.2e}（切空间正交）")
    return A, b, f, grad, x, g, pg


def run_sphere(a, steps=400, eta=0.05):
    A, b, f, grad, x, g, pg = a
    xs = x.copy()
    hist_proj, viol_proj = [], []
    for _ in range(steps):
        hist_proj.append(f(xs))
        gr = grad(xs)
        xs = xs - eta * (gr - xs * (xs @ gr))
        xs = xs / np.linalg.norm(xs)          # 回投到球面
        viol_proj.append(abs(np.linalg.norm(xs) - 1))

    xu = x.copy()
    hist_un, viol_un = [], []
    for _ in range(steps):
        hist_un.append(f(xu))
        xu = xu - eta * grad(xu)
        viol_un.append(abs(np.linalg.norm(xu) - 1))

    # 球面上的网格最优
    grid = np.linspace(0, 2 * np.pi, 200000)
    pts = np.stack([np.cos(grid), np.sin(grid)], axis=1)
    vals = 0.5 * np.einsum('ij,jk,ik->i', pts, A, pts) - pts @ b
    best = vals.min()
    print(f"    投影梯度下降：末值 f={hist_proj[-1]:.6f}（网格最优 {best:.6f}），"
          f"约束违反 {viol_proj[-1]:.1e}")
    print(f"    无约束梯度下降：末值 f={hist_un[-1]:.6f}，"
          f"约束违反 {viol_un[-1]:.1e}")
    return np.array(hist_proj), np.array(hist_un), viol_proj[-1], viol_un[-1]


# ============================================================
# 4. Stiefel 流形
# ============================================================
def stiefel_example(n=6, m=3):
    X, _ = np.linalg.qr(RNG.standard_normal((n, m)))
    G = RNG.standard_normal((n, m))
    XtG = X.T @ G
    sym = (XtG + XtG.T) / 2
    pg = G - X @ sym
    tangent_err = np.linalg.norm(X.T @ pg + pg.T @ X)

    S = RNG.standard_normal((m, m)); S = (S + S.T) / 2
    G0 = X @ S                                   # X^T G0 = S 对称
    pg0 = G0 - X @ ((X.T @ G0 + G0.T @ X) / 2)
    print(f"\n[4] Stiefel 流形：||X^T pg + pg^T X||={tangent_err:.2e}（切空间条件），"
          f"随机 G 的 ||pg||={np.linalg.norm(pg):.3f}")
    print(f"    取 G0=X S（X^T G0 对称）：||pg0||={np.linalg.norm(pg0):.2e}（驻点）")
    return pg, pg0


# ============================================================
# 5. 二阶条件
# ============================================================
def verify_second_order(d=5, k=2):
    def solve_kkt(A, b, J):
        K = np.block([[A, -J.T], [J, np.zeros((k, k))]])
        rhs = np.concatenate([b, np.zeros(k)])
        sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
        return sol[:d], sol[d:]

    J = RNG.standard_normal((k, d))
    P = projector(J)
    b = RNG.standard_normal(d)

    # 在 J 的行空间/零空间基下构造 A，使切空间方向上的曲率可控
    _, _, Vt = np.linalg.svd(J)
    Q = Vt.T                            # 前 k 列张成行空间，后 d-k 列张成零空间
    A_pos = Q @ np.diag([10.0, 10.0, 1.0, 2.0, 3.0]) @ Q.T
    x, c = solve_kkt(A_pos, b, J)
    eig_pos = np.linalg.eigvalsh(P @ A_pos @ P)

    A_ind = Q @ np.diag([10.0, 10.0, 1.0, -1.0, 3.0]) @ Q.T
    x2, c2 = solve_kkt(A_ind, b, J)
    eig_ind = np.linalg.eigvalsh(P @ A_ind @ P)

    print(f"\n[5] 二阶条件（投影 Hessian 特征值）：")
    print(f"    A 在切空间正定：{np.round(eig_pos, 4)}，最小 {eig_pos.min():.2e}"
          f"（≥0，约束极小）")
    print(f"    A 在切空间含负方向：{np.round(eig_ind, 4)}，最小 {eig_ind.min():.4f}"
          f"（<0，约束鞍点）")
    return eig_pos, eig_ind


def make_figure(a, hist_proj, hist_un, v_proj, v_un, pg_st, pg0_st):
    A, b, f, grad, x, g, pg = a
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (A) 球面几何：梯度与投影梯度
    ax = axes[0, 0]
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), 'k-', lw=1)
    xx, yy = np.meshgrid(np.linspace(-2.2, 2.2, 200), np.linspace(-2.2, 2.2, 200))
    F = 0.5 * (A[0, 0] * xx ** 2 + A[1, 1] * yy ** 2) - b[0] * xx - b[1] * yy
    ax.contour(xx, yy, F, levels=15, cmap='Blues', linewidths=1)
    ax.quiver(*x, *g, color='r', scale=12, width=0.012,
              label='欧氏梯度 $\\nabla f$')
    ax.quiver(*x, *pg, color='g', scale=12, width=0.012,
              label='投影梯度')
    ax.plot([x[0], x[0] + pg[0]], [x[1], x[1] + pg[1]], 'g')
    ax.set_aspect('equal')
    ax.set_title('(A) 球面约束下的梯度分解', fontsize=11)
    ax.legend(fontsize=9, loc='lower left')
    ax.grid(alpha=0.3)

    # (B) 等价性示意：两条 residual 逐点重合
    ax = axes[0, 1]
    d, k = 6, 3
    r1, r2 = [], []
    for _ in range(300):
        J = RNG.standard_normal((k, d))
        P = projector(J)
        g = RNG.standard_normal(d)
        r1.append(np.linalg.norm(P @ g))
        c, *_ = np.linalg.lstsq(J.T, g, rcond=None)
        r2.append(np.linalg.norm(g - J.T @ c))
    ax.loglog(r1, r2, '.', ms=5, color='#2b6cb0')
    ax.plot([1e-3, 1e1], [1e-3, 1e1], 'k--', lw=1, label='$y=x$')
    ax.set_xlabel('$\\|(I-J^\\dagger J)\\nabla f\\|$')
    ax.set_ylabel('$\\min_c\\|\\nabla f-J^T c\\|$')
    ax.set_title('(B) 微扰驻点条件 ≡ 拉格朗日乘子', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    # (C) 投影梯度下降 vs 无约束
    ax = axes[1, 0]
    ax.plot(hist_proj, lw=2,
            label=f'投影 GD（约束违反 {v_proj:.1e}）')
    ax.plot(hist_un, lw=2,
            label=f'无约束 GD（约束违反 {v_un:.1e}）')
    ax.set_xlabel('迭代步数')
    ax.set_ylabel('$f(x_t)$')
    ax.set_title('(C) 投影梯度下降留在球面上收敛', fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # (D) Stiefel 切空间条件
    ax = axes[1, 1]
    ax.bar(['随机 G\n$\\|X^Tpg+pg^TX\\|$', '构造 $G_0=XS$\n$\\|pg_0\\|$'],
           [np.linalg.norm(pg_st), np.linalg.norm(pg0_st)],
           color=['#ed8936', '#2b6cb0'])
    ax.set_yscale('log')
    ax.set_ylabel('范数（对数）')
    ax.set_title('(D) Stiefel：投影梯度必在切空间，对称时归零', fontsize=11)
    ax.grid(alpha=0.3, axis='y', which='both')

    plt.tight_layout()
    plt.savefig('fig_03_03_perturbation_constrained.png', dpi=150,
                bbox_inches='tight')
    print("\n图已保存：fig_03_03_perturbation_constrained.png")


if __name__ == '__main__':
    J, P = verify_projector()
    verify_equivalence()
    a = sphere_example()
    hist_proj, hist_un, v_proj, v_un = run_sphere(a)
    pg_st, pg0_st = stiefel_example()
    eig_pos, eig_ind = verify_second_order()
    make_figure(a, hist_proj, hist_un, v_proj, v_un, pg_st, pg0_st)
