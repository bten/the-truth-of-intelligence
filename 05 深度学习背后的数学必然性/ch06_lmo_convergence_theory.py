"""
LMO 优化器统一收敛理论验证：全量、随机与动量

参考：
- 苏剑林《Muon背后的优化理论：1. 全量、随机与动量》https://spaces.ac.cn/archives/12014
- 《Understanding Gradient Orthogonalization for Deep Learning
   via Non-Euclidean Trust-Region Optimization》https://arxiv.org/abs/2503.12645

核心结论（L-光滑、无需凸性）：
    LMO 更新：w_{t+1} = w_t - η g*_t,  g*_t = argmax_{||φ||≤1} <g_t, φ>
    对偶范数：||g||_* = <g, g*> = max_{||φ||≤1} <g, φ>

    全量：   (1/T) Σ ||g_t||_* ≤ Δ0/(Tη) + Lη/2
    随机：   E[(1/T) Σ ||g_t||_*] ≤ Δ0/(Tη) + 2ρσ/(√B) + Lη/2
    动量：   E[(1/T) Σ ||g_t||_*] ≤ Δ0/(Tη) + 2ρσ√(1-β)/(√B)
                                   + 2βLη/(1-β) + 2βG0/((1-β)T) + Lη/2

实验模型：矩阵线性回归 L(W) = 0.5 ||A W - B||_F^2
    - 参数范数取谱范数 ||W||_2，梯度对偶范数即核范数 ||G||_*
    - 光滑常数 L 由 von Neumann 迹不等式数值估计（理论上界 d·σ_max(A)^2 过松）
    - 全量/随机/动量三种情形分别数值验证上界与"噪声-偏差"权衡
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os


def get_chinese_font():
    font_candidates = ['SimHei', 'Microsoft YaHei', 'SimSun',
                       'Noto Sans CJK SC', 'Source Han Sans SC', 'WenQuanYi Micro Hei']
    for name in font_candidates:
        try:
            fp = fm.FontProperties(family=name)
            actual_font = fm.findfont(fp)
            if actual_font and os.path.exists(actual_font):
                print(f"成功加载中文字体: {name}")
                return fp
        except Exception:
            continue
    if os.name == 'nt':
        win_font_paths = ['C:/Windows/Fonts/simhei.ttf',
                          'C:/Windows/Fonts/msyh.ttc',
                          'C:/Windows/Fonts/simsun.ttc']
        for path in win_font_paths:
            if os.path.exists(path):
                fp = fm.FontProperties(fname=path)
                return fp
    print("警告：未找到中文字体")
    return fm.FontProperties(family='DejaVu Sans')


chinese_font = get_chinese_font()
plt.rcParams['font.sans-serif'] = [chinese_font.get_name(), 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 0. 问题设置：矩阵线性回归 + 数值光滑常数
# ============================================================
d = 40
rng = np.random.default_rng(42)
A = rng.standard_normal((d, d)) / np.sqrt(d)
B = rng.standard_normal((d, d))
W_star = np.linalg.pinv(A) @ B          # 全局最优点（Lmin = 0）
W0 = rng.standard_normal((d, d)) * 0.5
DELTA0 = 0.5 * np.sum((A @ W0 - B) ** 2)  # ℓ(w1) - ℓ_min


def estimate_smoothness_constant(Mat, n_samples=2000, seed=0):
    """
    数值估计 (谱范数参数, 核范数梯度) 对偶下的 Lipschitz 常数。

    由 von Neumann 迹不等式，精确常数为
        L = max_{U 为酉矩阵} ||A^T A U||_*
    对随机正交 U 采样取最大值即可逼近。理论上界 D·σ_max(A)^2 过于宽松。
    """
    local_rng = np.random.default_rng(seed)
    AtA = Mat.T @ Mat
    best = 0.0
    for _ in range(n_samples):
        Q, _ = np.linalg.qr(local_rng.standard_normal((d, d)))
        best = max(best, nuclear_norm(AtA @ Q))
    return best


def loss(W):
    return 0.5 * np.sum((A @ W - B) ** 2)


def grad(W):
    return A.T @ (A @ W - B)


def nuclear_norm(G):
    return np.sum(np.linalg.svd(G, compute_uv=False))


def lmo_msign(G):
    """矩阵谱范数下的对偶梯度：msign(G) = U V^T"""
    U, _, Vt = np.linalg.svd(G, full_matrices=False)
    return U @ Vt


# 范数等价常数 ρ：||G||_* ≤ sqrt(r) ||G||_F，这里 r = d
RHO = np.sqrt(d)

# 光滑常数（数值估计）：谱范数参数、核范数梯度对偶下的 Lipschitz 常数
L = estimate_smoothness_constant(A)


# ============================================================
# 1. 验证 L-光滑性引理的梯度形式与下降引理
# ============================================================
def verify_smoothness(n_trials=300):
    print("\n" + "=" * 70)
    print("1. 验证 L-光滑性：||∇ℓ(W1)-∇ℓ(W2)||_* ≤ L ||W1-W2||_2   (L 数值估计)")
    print("=" * 70)
    ratios = []
    for _ in range(n_trials):
        W1 = rng.standard_normal((d, d))
        W2 = rng.standard_normal((d, d))
        num = nuclear_norm(grad(W1) - grad(W2))
        den = np.linalg.norm(W1 - W2, 2)
        if den > 1e-12:
            ratios.append(num / den)
    print(f"L 数值估计值        = {L:.6f}")
    print(f"梯度差/参数差 最大值 = {max(ratios):.6f}  (应 ≤ L)")
    print(f"验证结果：{'通过' if max(ratios) <= L + 1e-8 else '失败'}")

    # 下降引理：ℓ(W+Δ) ≤ ℓ(W) + <∇ℓ(W), Δ> + (L/2)||Δ||_2^2
    excess, quad = [], []
    for _ in range(n_trials):
        W = rng.standard_normal((d, d)) * 0.5
        Delta = rng.standard_normal((d, d))
        step = rng.uniform(0.01, 1.0)  # 随机步长，使横轴铺开
        Wn = W + step * Delta / np.linalg.norm(Delta, 2)  # 归一化到谱范数 = step
        lhs = loss(Wn) - loss(W)
        rhs_lin = np.sum(grad(W) * (Wn - W))
        excess.append(lhs - rhs_lin)
        quad.append(0.5 * L * np.linalg.norm(Wn - W, 2) ** 2)
    excess = np.array(excess)
    quad = np.array(quad)
    print(f"下降引理：max(实测二阶增量 / 理论上界) = {np.max(excess / quad):.6f}  (应 ≤ 1)")
    print(f"验证结果：{'通过' if np.max(excess / quad) <= 1 + 1e-8 else '失败'}")
    return ratios, excess, quad


# ============================================================
# 2. 全量下降：收敛曲线与理论上界
# ============================================================
def run_full_batch(eta=0.1, T=2000):
    W = W0.copy()
    norms = np.zeros(T)
    for t in range(T):
        G = grad(W)
        norms[t] = nuclear_norm(G)
        W = W - eta * lmo_msign(G)
    avg_curve = np.cumsum(norms) / np.arange(1, T + 1)
    bound = DELTA0 / (np.arange(1, T + 1) * eta) + L * eta / 2
    print("\n" + "=" * 70)
    print("2. 全量下降：平均梯度范数与理论上界")
    print("=" * 70)
    for T_ in [10, 100, 1000, T]:
        b = DELTA0 / (T_ * eta) + L * eta / 2
        print(f"T={T_:5d}  平均||g||_* = {avg_curve[T_ - 1]:.5f}   上界 = {b:.5f}   "
              f"{'满足' if avg_curve[T_ - 1] <= b + 1e-9 else '超出'}")
    print(f"最终损失 ℓ(W_T) = {loss(W):.6e}  (ℓ_min = 0)")
    return avg_curve, bound, norms


# ============================================================
# 3. 随机梯度：Batch Size 与 1/√B 噪声
# ============================================================
def estimate_sigma2(W, n_draws=400, B_=4):
    """估计单样本梯度方差上界：E||g~-g||_F^2 ≈ σ²/B"""
    G = grad(W)
    vals = []
    for _ in range(n_draws):
        idx = rng.choice(d, B_, replace=False)
        G_hat = (d / B_) * (A[idx].T @ (A[idx] @ W - B[idx]))
        vals.append(np.sum((G_hat - G) ** 2))
    return B_ * np.mean(vals)


def run_stochastic_sweep(eta=0.1, T=1200, seeds=3):
    Batches = [1, 2, 4, 8, 16, 32]
    sigma2 = estimate_sigma2(W0)
    results = []
    print("\n" + "=" * 70)
    print("3. 随机梯度：不同 Batch Size 下的平均梯度范数（σ² ≈ %.4f）" % sigma2)
    print("=" * 70)
    for Bs in Batches:
        vals = []
        for s in range(seeds):
            local_rng = np.random.default_rng(1000 + s)
            W = W0.copy()
            norms = np.zeros(T)
            for t in range(T):
                idx = local_rng.choice(d, Bs, replace=False)
                G_hat = (d / Bs) * (A[idx].T @ (A[idx] @ W - B[idx]))
                norm_true = nuclear_norm(grad(W))
                norms[t] = norm_true
                W = W - eta * lmo_msign(G_hat)
            vals.append(np.mean(norms))
        emp = float(np.mean(vals))
        bound = DELTA0 / (T * eta) + 2 * RHO * np.sqrt(sigma2 / Bs) + L * eta / 2
        results.append((Bs, emp, bound))
        print(f"B={Bs:2d}  实测平均||g||_* = {emp:.5f}   理论上界 = {bound:.5f}   "
              f"{'满足' if emp <= bound + 1e-9 else '超出'}")
    return results, sigma2


# ============================================================
# 4. 动量：噪声下降 vs 滞后偏差的 U 形权衡
# ============================================================
def run_momentum_sweep(Bs=8, eta=0.08, T=1000, seeds=3):
    betas = np.linspace(0.0, 0.95, 20)
    sigma2 = estimate_sigma2(W0)
    G0 = nuclear_norm(grad(W0))
    empirical, theory_noise, theory_drift = [], [], []
    print("\n" + "=" * 70)
    print("4. 动量：β 扫描（B=%d, η=%.2f）" % (Bs, eta))
    print("=" * 70)
    for beta in betas:
        vals = []
        for s in range(seeds):
            local_rng = np.random.default_rng(2000 + s)
            W = W0.copy()
            m = np.zeros_like(W)
            norms = np.zeros(T)
            for t in range(T):
                idx = local_rng.choice(d, Bs, replace=False)
                G_hat = (d / Bs) * (A[idx].T @ (A[idx] @ W - B[idx]))
                m = beta * m + (1 - beta) * G_hat
                norms[t] = nuclear_norm(grad(W))
                W = W - eta * lmo_msign(m)
            vals.append(np.mean(norms))
        empirical.append(float(np.mean(vals)))
        noise = 2 * RHO * np.sqrt(sigma2 * (1 - beta) / Bs)
        drift = 2 * beta * L * eta / (1 - beta + 1e-12) + 2 * beta * G0 / ((1 - beta + 1e-12) * T)
        theory_noise.append(noise)
        theory_drift.append(drift)
    empirical = np.array(empirical)
    best = int(np.argmin(empirical))
    print(f"最优 β = {betas[best]:.3f}，对应平均||g||_* = {empirical[best]:.5f}")
    for i in [0, best, len(betas) - 1]:
        print(f"β={betas[i]:.3f}  实测={empirical[i]:.5f}  噪声项={theory_noise[i]:.5f}  "
              f"偏差项={theory_drift[i]:.5f}")
    return betas, empirical, np.array(theory_noise), np.array(theory_drift), sigma2


# ============================================================
# 5. 可视化
# ============================================================
def make_figure(ratios, excess, quad, avg_curve, bound, stoch_results,
                betas, emp_mom, noise_mom, drift_mom):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # 图 A：L-光滑性验证
    ax = axes[0, 0]
    ax.scatter(quad, excess, s=14, alpha=0.6, color='#2b6cb0', label='随机采样')
    lim = max(np.max(quad), np.max(excess)) * 1.05
    ax.plot([0, lim], [0, lim], 'r--', lw=1.5, label='理论上界斜率 1')
    ax.set_xlabel('理论二阶上界 $(L/2)\\|\\Delta W\\|_2^2$')
    ax.set_ylabel('实测增量 $\\ell(W+\\Delta W)-\\ell(W)-\\langle G,\\Delta W\\rangle$')
    ax.set_title('(A) L-光滑下降引理验证：实测增量恒在红线下', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # 图 B：全量收敛 1/T
    ax = axes[0, 1]
    Ts = np.arange(1, len(avg_curve) + 1)
    ax.loglog(Ts, avg_curve, color='#2b6cb0', lw=2, label='实测平均 $\\|g_t\\|_*$')
    ax.loglog(Ts, bound, 'r--', lw=1.5, label='上界 $\\Delta_0/(T\\eta)+L\\eta/2$')
    ax.loglog(Ts, DELTA0 / (Ts * 0.1), ':', color='gray', lw=1, label='参考 $\\propto 1/T$')
    ax.set_xlabel('迭代步数 $T$')
    ax.set_ylabel('平均梯度范数')
    ax.set_title('(B) 全量下降：损失 $\\propto 1/T$ 收敛且满足上界', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    # 图 C：随机 Batch Size
    ax = axes[1, 0]
    Bs_arr = np.array([r[0] for r in stoch_results], dtype=float)
    emp = np.array([r[1] for r in stoch_results])
    bnd = np.array([r[2] for r in stoch_results])
    ax.plot(Bs_arr, emp, 'o-', color='#2b6cb0', lw=2, label='实测平均 $\\|g_t\\|_*$')
    C = emp[0] * np.sqrt(Bs_arr[0])
    ax.plot(Bs_arr, C / np.sqrt(Bs_arr), ':', color='gray', lw=1.2, label='拟合 $\\propto 1/\\sqrt{B}$')
    ax.set_xscale('log')
    ax.set_xlabel('Batch Size $B$')
    ax.set_ylabel('平均梯度范数')
    ax.set_title('(C) 随机梯度：噪声随 $1/\\sqrt{B}$ 下降（上界见终端输出）', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    # 图 D：动量 β 权衡（左轴实测，右轴归一化理论形状）
    ax = axes[1, 1]
    ax.plot(betas, emp_mom, 'o-', color='#2b6cb0', lw=2, label='实测平均 $\\|g_t\\|_*$')
    best = int(np.argmin(emp_mom))
    ax.axvline(betas[best], color='k', ls=':', lw=1)
    ax.annotate(f'最优 β≈{betas[best]:.2f}', xy=(betas[best], emp_mom[best]),
                xytext=(betas[best] + 0.06, emp_mom[best] * 1.25), fontsize=9,
                arrowprops=dict(arrowstyle='->', color='k'))
    ax.set_xlabel('动量系数 $\\beta$')
    ax.set_ylabel('平均梯度范数（实测）', color='#2b6cb0')
    ax.tick_params(axis='y', labelcolor='#2b6cb0')
    ax.grid(alpha=0.3)

    ax2 = ax.twinx()
    noise_shape = noise_mom / np.max(noise_mom)
    drift_shape = drift_mom / np.max(drift_mom)
    ax2.plot(betas, noise_shape, '--', color='#2f855a', lw=1.5, label='噪声项形状 $\\propto\\sqrt{1-\\beta}$')
    ax2.plot(betas, drift_shape, '--', color='#c53030', lw=1.5, label='滞后偏差形状 $\\propto\\beta/(1-\\beta)$')
    ax2.set_ylabel('归一化理论形状', color='#4a5568')
    ax2.set_ylim(0, 1.15)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc='upper center')
    ax.set_title('(D) 动量：降噪与滞后偏差的 U 形权衡', fontsize=11)

    plt.tight_layout()
    plt.savefig('fig_05_06_lmo_convergence.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\n图已保存：fig_05_06_lmo_convergence.png")


if __name__ == '__main__':
    print(f"参数维度 d={d}, 光滑常数 L={L:.4f}, Δ0={DELTA0:.4f}, ρ=√d={RHO:.4f}")
    ratios, excess, quad = verify_smoothness()
    avg_curve, bound, _ = run_full_batch()
    stoch_results, sigma2 = run_stochastic_sweep()
    betas, emp_mom, noise_mom, drift_mom, _ = run_momentum_sweep()
    make_figure(ratios, excess, quad, avg_curve, bound, stoch_results,
                betas, emp_mom, noise_mom, drift_mom)
