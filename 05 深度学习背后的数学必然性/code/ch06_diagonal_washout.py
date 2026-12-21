"""
对角预条件（Adam/RMSProp）在"正交最慢下降"下被洗去基底

核心内容：
1. 对角预条件的更新量为 N ⊙ G；插入 Kronecker 正交变换 O = Y ⊗ X 后
   变为 Φ = Xᵀ(N ⊙ XGYᵀ)Y，优化目标可统一写成 f(XGYᵀ) 的形式
2. 关键恒等式：tr(GᵀXᵀ(N ⊙ XGYᵀ)Y) = ‖N^{⊙1/2} ⊙ XGYᵀ‖_F²
3. 驻点条件推出 XᵀKY = UDVᵀ，从而 Φ = UDVᵀ：
   左右奇异向量退化为梯度（动量）的奇异向量，N 的基底信息被完全洗掉
4. Kronecker + 方阵情形 |det Φ| 与正交变换无关；对角情形无此性质
5. 奇异值谱趋于均匀，但一般不严格等于 msign 的完全平坦

参考：苏剑林《慢即是快：2. Adam的尽头还是Muon？》https://spaces.ac.cn/archives/11964
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from scipy.linalg import expm
from scipy.optimize import minimize


def get_chinese_font():
    candidates = ['SimHei', 'Microsoft YaHei', 'SimSun',
                  'Noto Sans CJK SC', 'Source Han Sans SC', 'WenQuanYi Micro Hei']
    for name in candidates:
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


# ============================================================
# 0. 基础工具
# ============================================================

def random_orthogonal(rng, n):
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return Q * np.sign(np.diag(Q))


def skew_to_orth(p, n):
    """把 n(n-1)/2 个参数映射为正交矩阵：X = expm(skew(p))"""
    A = np.zeros((n, n))
    idx = np.triu_indices(n, k=1)
    A[idx] = p
    S = A - A.T
    return expm(S)


def singular_vector_residual(Phi, G):
    """度量 Φ 是否具有 U D Vᵀ 形式（U, V 取自 G 的 SVD）

    residual = || Φ - U (Uᵀ Φ V) Vᵀ ||_F / ||Φ||_F
    若 Φ = U D Vᵀ，则残差为 0。
    """
    U, _, Vt = np.linalg.svd(G, full_matrices=False)
    V = Vt.T
    proj = U @ (U.T @ Phi @ V) @ V.T
    return np.linalg.norm(Phi - proj) / (np.linalg.norm(Phi) + 1e-15)


# ============================================================
# 1. 目标函数与优化
# ============================================================

def objective_hadamard(p, G, N, n, m):
    """f(X, Y) = tr(Gᵀ Xᵀ (N ⊙ XGYᵀ) Y)"""
    nx = n * (n - 1) // 2
    X = skew_to_orth(p[:nx], n)
    Y = skew_to_orth(p[nx:], m)
    Z = X @ G @ Y.T
    return np.trace(G.T @ X.T @ (N * Z) @ Y)


def objective_kronecker(p, G, P, Q, n, m):
    """f(X, Y) = tr(Gᵀ Xᵀ (P X G Yᵀ Q) Y)"""
    nx = n * (n - 1) // 2
    X = skew_to_orth(p[:nx], n)
    Y = skew_to_orth(p[nx:], m)
    Z = X @ G @ Y.T
    return np.trace(G.T @ X.T @ (P @ Z @ Q) @ Y)


def unpack(p, n, m):
    nx = n * (n - 1) // 2
    return skew_to_orth(p[:nx], n), skew_to_orth(p[nx:], m)


def optimize_orthogonal(G, n, m, N=None, P=None, Q=None, seed=0, maxiter=3000):
    rng = np.random.default_rng(seed)
    n_params = n * (n - 1) // 2 + m * (m - 1) // 2
    p0 = rng.normal(0, 0.3, n_params)

    if N is not None:
        fun = lambda p: objective_hadamard(p, G, N, n, m)
    else:
        fun = lambda p: objective_kronecker(p, G, P, Q, n, m)

    res = minimize(fun, p0, method='BFGS',
                   options={'maxiter': maxiter, 'gtol': 1e-12})
    X, Y = unpack(res.x, n, m)
    return X, Y, res.fun


# ============================================================
# 2. 实验一：恒等式与驻点条件（UDVᵀ 形式）
# ============================================================

def experiment_udv():
    print("\n" + "=" * 68)
    print("实验一：恒等式验证 与 驻点处的 UDVᵀ 结构")
    print("=" * 68)

    rng = np.random.default_rng(2026)
    n, m = 6, 4
    G = rng.normal(0, 1, (n, m))
    N = np.exp(rng.normal(0, 1.0, (n, m)))          # 正的对角预条件权重
    P = np.diag(np.exp(rng.normal(0, 1.0, n)))
    Q = np.diag(np.exp(rng.normal(0, 1.0, m)))

    X = random_orthogonal(rng, n)
    Y = random_orthogonal(rng, m)

    # --- 恒等式 ---
    lhs = np.trace(G.T @ X.T @ (N * (X @ G @ Y.T)) @ Y)
    rhs = np.linalg.norm(np.sqrt(N) * (X @ G @ Y.T)) ** 2
    err = abs(lhs - rhs) / abs(rhs)
    print(f"\n[恒等式] tr(GᵀXᵀ(N⊙XGYᵀ)Y) = ‖N^{{⊙1/2}}⊙XGYᵀ‖_F²，相对误差 = {err:.2e}")
    assert err < 1e-12

    # --- 随机基底下的残差 ---
    res_random = [singular_vector_residual(Xk.T @ (N * (Xk @ G @ Yk.T)) @ Yk, G)
                  for Xk, Yk in ((random_orthogonal(rng, n), random_orthogonal(rng, m))
                                 for _ in range(20))]
    print(f"[对照] 随机正交基底：Φ 到 UDVᵀ 形式的平均相对残差 = {np.mean(res_random):.3f}")

    # --- 优化后 ---
    Xo, Yo, _ = optimize_orthogonal(G, n, m, N=N)
    Phi_had = Xo.T @ (N * (Xo @ G @ Yo.T)) @ Yo
    res_had = singular_vector_residual(Phi_had, G)

    Xk, Yk, _ = optimize_orthogonal(G, n, m, P=P, Q=Q)
    Phi_kron = Xk.T @ (P @ Xk @ G @ Yk.T @ Q) @ Yk
    res_kron = singular_vector_residual(Phi_kron, G)

    print(f"[对角预条件]  优化后残差 = {res_had:.2e}")
    print(f"[Kronecker]   优化后残差 = {res_kron:.2e}")
    assert res_had < 1e-6 and res_kron < 1e-6

    # --- 谱的均匀化程度 ---
    s_raw = np.linalg.svd(N * G, compute_uv=False)
    s_had = np.linalg.svd(Phi_had, compute_uv=False)
    U, S, Vt = np.linalg.svd(G, full_matrices=False)
    s_msign = np.ones_like(S)

    def spread(s):
        return s.max() / (s.min() + 1e-15)

    print("\n[谱] 奇异值最大/最小比（越接近 1 越均匀）：")
    print(f"  原始对角更新 N⊙G : {spread(s_raw):10.2f}")
    print(f"  正交最慢下降后 Φ : {spread(s_had):10.2f}")
    print(f"  Muon 的 msign(G) : {spread(s_msign):10.2f}")

    # ---- 绘图 ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    labels = ['随机基底\n（20 次平均）', '对角预条件\n优化后', 'Kronecker\n优化后']
    vals = [np.mean(res_random), res_had, res_kron]
    bars = axes[0].bar(labels, [max(v, 1e-16) for v in vals],
                       color=['gray', 'coral', 'seagreen'], alpha=0.85)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, max(v, 1e-16) * 1.6,
                     f'{v:.1e}', ha='center', va='bottom', fontsize=9)
    axes[0].set_yscale('log')
    axes[0].set_ylabel(r'$\Phi$ 偏离 $UDV^{\top}$ 的相对残差', fontsize=12)
    axes[0].set_title('优化后更新量只剩“奇异值自由度”', fontsize=13)
    axes[0].grid(True, axis='y', alpha=0.3)
    axes[0].set_ylim(1e-18, 10)

    axes[1].plot(np.sort(s_raw), 'o-', label='原始 N⊙G')
    axes[1].plot(np.sort(s_had), 's-', label=r'正交最慢下降后 $\Phi$')
    axes[1].plot(np.sort(s_msign), '^--', label=r'Muon 的 $\mathrm{msign}(G)$')
    axes[1].set_xlabel('奇异值序号', fontsize=12)
    axes[1].set_ylabel('奇异值', fontsize=12)
    axes[1].set_title('洗基只留下“谱”：谱趋向均匀但未必完全平坦', fontsize=13)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_06_diag_washout_udv.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n[图] 已保存 fig_05_06_diag_washout_udv.png")

    return res_random, res_had, res_kron


# ============================================================
# 3. 实验二：奇异值之积（行列式）是否被正交变换保持
# ============================================================

def experiment_determinant():
    print("\n" + "=" * 68)
    print("实验二：|det Φ| 在正交变换下是否恒定")
    print("=" * 68)

    rng = np.random.default_rng(7)
    n = m = 4
    G = rng.normal(0, 1, (n, m))
    N = np.exp(rng.normal(0, 1.0, (n, m)))
    P = np.diag(np.exp(rng.normal(0, 1.0, n)))
    Q = np.diag(np.exp(rng.normal(0, 1.0, m)))

    det_kron, det_had = [], []
    for _ in range(200):
        X = random_orthogonal(rng, n)
        Y = random_orthogonal(rng, m)
        Phi_k = X.T @ (P @ X @ G @ Y.T @ Q) @ Y
        Phi_h = X.T @ (N * (X @ G @ Y.T)) @ Y
        det_kron.append(abs(np.linalg.det(Phi_k)))
        det_had.append(abs(np.linalg.det(Phi_h)))

    det_kron = np.array(det_kron)
    det_had = np.array(det_had)
    target = abs(np.linalg.det(P) * np.linalg.det(G) * np.linalg.det(Q))

    print(f"\n[Kronecker 方阵] 理论值 |det P·det G·det Q| = {target:.6f}")
    print(f"  200 次随机正交变换：均值 = {det_kron.mean():.6f}，"
          f"最大偏差 = {np.max(np.abs(det_kron - target)):.2e}")
    print(f"[对角（Hadamard）] 200 次随机正交变换：")
    print(f"  均值 = {det_had.mean():.6f}，最小 = {det_had.min():.6f}，"
          f"最大 = {det_had.max():.6f}，变异系数 = {det_had.std() / det_had.mean():.3f}")
    print("[结论] Kronecker 情形奇异值之积严格不变（行列式乘性），")
    print("       对角情形 Hadamard 积不保持行列式，“积为常数”只能作为猜测")

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.hist(det_had, bins=24, alpha=0.75, color='coral', label='对角预条件 $|\\det\\Phi|$')
    ax.axvline(target, color='seagreen', linewidth=2.5,
               label=f'Kronecker 恒定值 {target:.4f}')
    ax.axvline(det_had.mean(), color='steelblue', linestyle='--', linewidth=2,
               label=f'对角情形均值 {det_had.mean():.4f}')
    ax.set_xlabel(r'$|\det\Phi|$', fontsize=12)
    ax.set_ylabel('频数', fontsize=12)
    ax.set_title('“奇异值之积为常数”：Kronecker 严格成立，对角近似只是猜测', fontsize=12.5)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('fig_05_06_diag_washout_det.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n[图] 已保存 fig_05_06_diag_washout_det.png")

    return target, det_kron, det_had


# ============================================================
# 主函数
# ============================================================

def main():
    print("=" * 68)
    print("对角预条件的洗基：Adam 的尽头还是 Muon？")
    print("=" * 68)

    experiment_udv()
    experiment_determinant()

    print("\n" + "=" * 68)
    print("全部验证通过！")
    print("=" * 68)


if __name__ == '__main__':
    main()
