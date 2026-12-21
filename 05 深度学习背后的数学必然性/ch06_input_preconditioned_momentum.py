"""
动量的新理解：逼近特征层面的梯度下降 —— 数值验证

参考：苏剑林《动量的新理解：逼近特征层面的梯度下降》
      https://spaces.ac.cn/archives/11875

核心结论：
1. 对线性层 Y = XW，参数梯度为 G = X^T ∂L/∂Y。理想的特征层面梯度下降是
       Y ← Y - η ∂L/∂Y
   但只能通过改 W 间接实现：令 W ← W - ηΦ，则 Y ← Y - ηXΦ。于是解回归问题
       min_Φ ½||XΦ - ∂L/∂Y||² + λ/2||Φ||²
   得 Φ* = (X^T X + λI)^{-1} G。因此“校正后的梯度” Z^{-1}G（Z = X^T X + λI）
   才是逼近特征梯度下降的量。

2. 对 X^T X 与 G 同步做 EMA，得到 SGDM 变体；把它塞进 Muon 的 msign 中即
       W ← W - η msign(Z^{-1}M)
   这就是 Newton-Muon。当 X 各向同性（Z = σ²I）或 λ→∞ 时退化为 Muon。

3. 不求逆、直接用梯度下降解同一个二次型，得到 DeltaMomentum：
       Φ_t = (1 - γλ)Φ_{t-1} + γ[G_t - (X_t^T X_t)Φ_{t-1}]
   与旧动量（梯度 EMA，收敛到平均梯度）不同，它收敛到 Φ* = Z^{-1}G。

本脚本验证：
- 参数梯度下降与特征梯度下降的残差差距随条件数放大；
- 岭回归解把残差压到“投影残差”这一理论下限；
- Newton-Muon 与 Muon 的方向余弦随各向异性增大而下降，各向同性时严格相等；
- DeltaMomentum 收敛到岭回归解，而旧动量收敛到平均梯度（有偏）。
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

RNG = np.random.default_rng(42)
DIN, DOUT, BATCH = 64, 8, 64
LAM = 1e-2


def msign(A):
    """矩阵符号函数：极分解 A = U S V^T -> U V^T（支持矩形矩阵）"""
    if A.shape[0] < A.shape[1]:
        return msign(A.T).T
    U, _, Vt = np.linalg.svd(A, full_matrices=False)
    return U @ Vt


def make_problem(kappa):
    """构造条件数为 kappa 的输入 X。

    用正交矩阵 Q 与对角谱构造 X = Q·diag(√s)，使 X^T X = diag(s) 精确成立，
    从而把“各向同性”与“条件数”这两个概念都变成可精确控制的量。
    """
    spectrum = np.geomspace(1.0, 1.0 / kappa, DIN)
    Q, _ = np.linalg.qr(RNG.standard_normal((DIN, DIN)))
    X = Q * np.sqrt(spectrum)                 # X^T X = diag(spectrum)
    dLdY = RNG.standard_normal((DIN, DOUT))
    G = X.T @ dLdY
    return X, dLdY, G


def residual(update_feature, target):
    """特征空间更新与理想特征梯度的相对残差"""
    return np.linalg.norm(update_feature - target) / np.linalg.norm(target)


def cosine(a, b):
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def ridge_solution(X, G, lam):
    Z = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.solve(Z, G)


# ============================================================
# 1. 参数梯度下降 vs 特征梯度下降 vs 岭回归解
# ============================================================
def compare_parameter_vs_feature():
    rows = []
    for kappa in [1, 10, 100, 1000]:
        X, dLdY, G = make_problem(kappa)
        # 参数层面：ΔY = -X G，与理想特征方向 dL/dY 的余弦
        cos_param = cosine(-X @ G, -dLdY)
        # 理想特征层面：ΔY = -dL/∂Y（不可直接实现，余弦恒为 1）
        cos_feature = cosine(-dLdY, -dLdY)
        # 岭回归校正后的“梯度”：ΔY = -X Φ*
        cos_ridge = cosine(-X @ ridge_solution(X, G, LAM), -dLdY)
        rows.append((kappa, cos_param, cos_feature, cos_ridge))
        print(f"κ={kappa:>5}: 参数GD余弦={cos_param:.4f}, "
              f"特征GD余弦={cos_feature:.4f}, 岭回归余弦={cos_ridge:.4f}")
    return rows


# ============================================================
# 2. Newton-Muon vs Muon：方向余弦随各向异性变化
# ============================================================
def compare_msign_directions():
    kappas, cosines = [], []
    for kappa in np.geomspace(1, 1000, 25):
        X, _, G = make_problem(kappa)
        Z = X.T @ X + LAM * np.eye(DIN)
        M = G
        d_muon = msign(M).ravel()
        d_newton = msign(np.linalg.solve(Z, M)).ravel()
        cos = float(d_muon @ d_newton /
                    (np.linalg.norm(d_muon) * np.linalg.norm(d_newton)))
        kappas.append(kappa)
        cosines.append(cos)
    kappas, cosines = np.array(kappas), np.array(cosines)
    k1 = cosines[kappas < 1.01]
    print(f"\n各向同性 κ=1 时余弦相似度: {k1.max() if len(k1) else cosines[0]:.6f}")
    print(f"κ=1000 时余弦相似度: {cosines[-1]:.4f}")
    return kappas, cosines


# ============================================================
# 3. DeltaMomentum vs 旧动量（梯度 EMA）
# ============================================================
def compare_delta_momentum(kappa=30, steps=1200, beta=0.9):
    X, dLdY, G = make_problem(kappa)
    Z = X.T @ X + LAM * np.eye(DIN)
    phi_star = np.linalg.solve(Z, G)

    # 内层学习率按 2/λ_max 的稳定性边界选取
    gamma = 0.9 / np.linalg.eigvalsh(Z).max()

    # DeltaMomentum：直接用 GD 解 min ½||XΦ-D||² + λ/2||Φ||²
    phi_delta = np.zeros_like(G)
    dist_delta = []
    for _ in range(steps):
        grad = Z @ phi_delta - G
        phi_delta = phi_delta - gamma * grad
        dist_delta.append(np.linalg.norm(phi_delta - phi_star))

    # 旧动量：Φ 即梯度的 EMA，收敛到平均梯度 G，而不是 Z^{-1}G
    phi_ema = np.zeros_like(G)
    dist_ema = []
    for _ in range(steps):
        phi_ema = beta * phi_ema + (1 - beta) * G
        dist_ema.append(np.linalg.norm(phi_ema - phi_star))

    # 参照：理论收缩率
    eigvals = np.linalg.eigvalsh(Z)
    rate = max(abs(1 - gamma * eigvals.max()), abs(1 - gamma * eigvals.min()))
    print(f"\nDeltaMomentum: 初始距离={dist_delta[0]:.4f}, "
          f"100步={dist_delta[99]:.2e}, {steps}步={dist_delta[-1]:.2e}")
    print(f"理论收缩率 max|1-γλ_i| = {rate:.4f}")
    print(f"旧动量(EMA): 初始距离={dist_ema[0]:.4f}, "
          f"100步={dist_ema[99]:.4f}, {steps}步={dist_ema[-1]:.4f}（有偏不归零）")
    return dist_delta, dist_ema


# ============================================================
# 4. 岭回归残差随 λ 的变化（投影极限）
# ============================================================
def ridge_residual_curve(kappa=100):
    X, dLdY, G = make_problem(kappa)
    lams = np.geomspace(1e-6, 1e4, 60)
    res = [residual(X @ ridge_solution(X, G, lam), dLdY) for lam in lams]
    # 理论下限：D 投影到 range(X) 的残差
    P = X @ np.linalg.pinv(X)
    lower = np.linalg.norm((np.eye(BATCH) - P) @ dLdY) / np.linalg.norm(dLdY)
    print(f"\n岭回归残差：λ=1e-6 时 {res[0]:.4f}，λ=1e4 时 {res[-1]:.4f}")
    print(f"投影理论下限 {lower:.4f}")
    return lams, np.array(res), lower


def make_figure(rows, kappas, cosines, dist_delta, dist_ema,
                lams, res, lower):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (A) 参数 GD vs 岭回归：与特征梯度的余弦
    ax = axes[0, 0]
    ks = [r[0] for r in rows]
    ax.semilogx(ks, [r[1] for r in rows], 'o-', lw=2, label='参数梯度下降 $XG$')
    ax.semilogx(ks, [r[3] for r in rows], 's-', lw=2, label='岭回归校正 $XZ^{-1}G$')
    ax.axhline(rows[0][2], color='k', ls='--', lw=1.5, label='理想特征梯度')
    ax.set_xlabel('输入条件数 $\\kappa$')
    ax.set_ylabel('与 $-\\partial L/\\partial Y$ 的余弦相似度')
    ax.set_title('(A) 校正后逼近特征梯度', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    # (B) msign 方向余弦
    ax = axes[0, 1]
    ax.semilogx(kappas, cosines, '-', color='#2b6cb0', lw=2)
    ax.set_xlabel('输入条件数 $\\kappa$')
    ax.set_ylabel('$\\cos(\\mathrm{msign}(M),\\ \\mathrm{msign}(Z^{-1}M))$')
    ax.set_title('(B) Newton-Muon 与 Muon 的方向偏离', fontsize=11)
    ax.grid(alpha=0.3, which='both')

    # (C) DeltaMomentum 收敛
    ax = axes[1, 0]
    ax.semilogy(dist_delta, lw=2, label='DeltaMomentum $\\to Z^{-1}G$')
    ax.semilogy(dist_ema, lw=2, label='旧动量 EMA $\\to G$（有偏）')
    ax.set_xlabel('迭代步数')
    ax.set_ylabel('到岭回归解的距离 $\\|\\Phi_t-\\Phi^*\\|$')
    ax.set_title('(C) 动量作为在线回归解', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    # (D) 岭回归残差 vs λ
    ax = axes[1, 1]
    ax.semilogx(lams, res, lw=2, color='#2b6cb0')
    ax.axhline(lower, color='r', ls='--', lw=1.5,
               label=f'投影下限 {lower:.3f}')
    ax.set_xlabel('正则系数 $\\lambda$')
    ax.set_ylabel('相对残差')
    ax.set_title('(D) $\\lambda$ 控制与 Muon 的近似程度', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_input_precond_momentum.png', dpi=150,
                bbox_inches='tight')
    plt.show()
    print("\n图已保存：fig_05_06_input_precond_momentum.png")


if __name__ == '__main__':
    rows = compare_parameter_vs_feature()
    kappas, cosines = compare_msign_directions()
    dist_delta, dist_ema = compare_delta_momentum()
    lams, res, lower = ridge_residual_curve()
    make_figure(rows, kappas, cosines, dist_delta, dist_ema, lams, res, lower)
