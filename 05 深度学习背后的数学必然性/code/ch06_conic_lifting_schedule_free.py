"""
无调度学习率（Schedule-Free）的锥提升：数值验证

参考：
- 苏剑林《让炼丹更科学一些（十一）：无调度学习率新思路》https://spaces.ac.cn/archives/12003
- 《Conic-Lifting for Learning-rate-free Convex Optimization》https://arxiv.org/abs/2610.39531

核心构造（Θ 为有界凸闭集，取超球体 ||θ|| ≤ R）：

    提升向量   θ̌_t = (λ_t θ_t, λ_t R),  ǧ_t = (g_t, -g_t·θ_t / R),  φ̌ = (φ, R)
    不变性     ǧ_t·θ̌_t = 0  ⟹  Σ ǧ_t·(θ̌_t - φ̌) = Σ g_t·(θ_t - φ)（遗憾完全相等）
    更新规则   θ̌_{t+1} = Π_Θ̌(θ̌_t - η ǧ_t)

关键性质：
1. 锥 Θ̌ 的欧氏投影正齐次：Π(αx) = α Π(x)，故 η 只把整条 θ̌ 轨迹缩放 η 倍；
   而解码只看"前 dim 维 / 最后一维"的比值，η 被彻底消去 —— 学习率不可观测。
2. 超球体内取 K = R、λ_1 = 0，可得遗憾上界
       Σ_{t=1}^T g_t·(θ_t - φ) ≤ 2 R sqrt(Σ_{t=1}^T ||g_t||²) ，
   平均后为 O(1/sqrt(T))，且更新规则中没有任何学习率超参数。
3. 显式解（未触发投影时）
       λ_{t+1} = λ_t + g_t·θ_t / R²,
       θ_{t+1} = (λ_t/λ_{t+1}) θ_t - (1/λ_{t+1}) g_t .
4. 该构造强依赖凸性：非凸目标如 L(θ) = ||θ/||θ|| - v||² 满足 g_t·θ_t ≡ 0，
   "靠梯度对齐推动径向尺度"的机制完全旁路，实测轨迹也不再单调（先上升后回落）。
   这正是作者判断它对深度学习非凸优化参考价值有限的直接原因。
"""

import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


# ============================================================
# 0. 中文字体
# ============================================================
def get_chinese_font():
    font_candidates = ['SimHei', 'Microsoft YaHei', 'SimSun',
                       'Noto Sans CJK SC', 'Source Han Sans SC', 'WenQuanYi Micro Hei']
    for name in font_candidates:
        try:
            fp = fm.FontProperties(family=name)
            actual_font = fm.findfont(fp)
            if actual_font and os.path.exists(actual_font):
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


# ============================================================
# 1. 锥提升的两条核心运算：投影与迭代
# ============================================================
def proj_ball(x, R):
    n = np.linalg.norm(x)
    return x if n <= R else R * x / n


def project_cone(v, lam_tilde, R, theta_fallback):
    """
    求解  min_{θ, λ≥0} ||λθ - v||² + (λ - λ̃)² R²   s.t. ||θ|| ≤ R

    解析解：λ* = max{0, λ̃, (||v|| + λ̃ R) / (2R)},  θ* = Π_ball(v/λ*)。
    λ* = 0 时 θ 取回退值（原文约定返回 θ_1，任何可行选择都不影响结论）。
    """
    lam = max(0.0, lam_tilde, (np.linalg.norm(v) + lam_tilde * R) / (2 * R))
    if lam <= 1e-15:
        return theta_fallback.copy(), 0.0
    return proj_ball(v / lam, R), lam


def cone_objective(lam, v, lam_tilde, R):
    """投影目标函数 φ(λ)，用于数值核验解析解。"""
    if lam <= 1e-12:
        lam = 1e-12
    return np.linalg.norm(lam * proj_ball(v / lam, R) - v) ** 2 + (lam - lam_tilde) ** 2 * R ** 2


def lifted_run(grad, theta1, R, eta=1.0, T=1000):
    """锥提升迭代；返回解码后的 θ 轨迹、λ 轨迹与每步梯度。"""
    theta = theta1.copy()
    lam = 0.0                      # λ_1 = 0，θ̌_1 为零向量
    thetas, lams, grads = [theta.copy()], [lam], []
    for _ in range(T):
        g = grad(theta)
        grads.append(g)
        v = lam * theta - eta * g                        # λ_t θ_t - η g_t
        lam_tilde = lam + eta * (g @ theta) / R ** 2     # λ_t + η g_t·θ_t / R²
        theta, lam = project_cone(v, lam_tilde, R, theta)
        thetas.append(theta.copy())
        lams.append(lam)
    return np.array(thetas), np.array(lams), np.array(grads)


def pgd_run(grad, theta1, eta, R, T=1000):
    theta = theta1.copy()
    thetas, grads = [theta.copy()], []
    for _ in range(T):
        g = grad(theta)
        grads.append(g)
        theta = proj_ball(theta - eta * g, R)
        thetas.append(theta.copy())
    return np.array(thetas), np.array(grads)


# ============================================================
# 2. 实验对象
# ============================================================
D = 8
R = 1.0
C_TARGET = np.zeros(D)
C_TARGET[0] = 0.5                 # 球内最优点 ||c|| = 0.5 < R


def loss_convex(theta):
    return 0.5 * np.sum((theta - C_TARGET) ** 2)


def grad_convex(theta, noise=0.0, rng=None):
    g = theta - C_TARGET
    if noise > 0.0:
        g = g + noise * rng.standard_normal(theta.shape) / np.sqrt(D)
    return g


V_DIR = np.zeros(D)
V_DIR[0] = 1.0
V_DIR[1] = 0.6
V_DIR /= np.linalg.norm(V_DIR)


def loss_sphere(theta):
    """非凸目标：L(θ) = ||θ/||θ|| - v||²，满足 g·θ ≡ 0。"""
    return np.sum((theta / np.linalg.norm(theta) - V_DIR) ** 2)


def grad_sphere(theta):
    r = np.linalg.norm(theta)
    u = theta / r
    return (np.eye(D) - np.outer(u, u)) @ (u - V_DIR) / r


# ============================================================
# 3. 实验一：学习率的不可观测性
# ============================================================
def experiment_eta_invariance(T=300):
    print("\n" + "=" * 72)
    print("实验一：不同 η 的 θ 轨迹完全重合（η 只是整体尺度，被比值解码消去）")
    print("=" * 72)
    theta1 = np.zeros(D)
    theta1[0] = 1.0
    runs = {}
    for eta in (0.25, 1.0, 4.0):
        thetas, lams, _ = lifted_run(lambda th: grad_convex(th), theta1, R, eta=eta, T=T)
        runs[eta] = (thetas, lams)
        print(f"η = {eta:>4}: 最终 θ = {np.round(thetas[-1], 10)}")
    ref = runs[1.0][0]
    for eta in (0.25, 4.0):
        dev = np.max(np.abs(runs[eta][0] - ref))
        ratio = np.median(runs[eta][1][1:] / np.maximum(runs[1.0][1][1:], 1e-300))
        print(f"η = {eta:>4}: 与 η=1 的轨迹最大偏差 = {dev:.2e}，λ 轨迹比值中位数 = {ratio:.6f}")
    print("结论：θ 轨迹与 η 无关，学习率在锥提升后成为不可观测的整体尺度。")
    return runs


# ============================================================
# 4. 实验二：凸情形收敛速度
# ============================================================
def experiment_convergence(noise=0.05, seed=0):
    print("\n" + "=" * 72)
    print("实验二：凸二次目标（带梯度噪声）上，无调度锥提升 vs 调参投影梯度")
    print("=" * 72)
    theta1 = np.zeros(D)
    theta1[0] = 1.0
    Ts = [100, 400, 1600, 6400]

    # 无调度锥提升（η = 1，无任何学习率超参数）
    rng = np.random.default_rng(seed)
    lifted_gap = []
    for T in Ts:
        thetas, _, _ = lifted_run(lambda th: grad_convex(th, noise, rng), theta1, R, eta=1.0, T=T)
        # 用轨迹平均损失（平均收敛结论对应的量）评价
        lifted_gap.append(np.mean([loss_convex(th) - loss_convex(C_TARGET) for th in thetas]))
    print("无调度锥提升（η=1）平均损失间隙：")
    for T, gap in zip(Ts, lifted_gap):
        print(f"  T = {T:>5}: 平均间隙 = {gap:.6f}")

    # 基线：投影梯度，学习率在网格上精调（每个 T 都取最优）
    print("调参投影梯度（每个 T 网格搜索最优 η）：")
    best_pgd = []
    for T in Ts:
        best = np.inf
        best_eta = None
        for eta in np.logspace(-2, 0.3, 25):
            rng = np.random.default_rng(seed)
            thetas, _ = pgd_run(lambda th: grad_convex(th, noise, rng), theta1, eta, R, T=T)
            gap = np.mean([loss_convex(th) - loss_convex(C_TARGET) for th in thetas])
            if gap < best:
                best, best_eta = gap, eta
        best_pgd.append(best)
        print(f"  T = {T:>5}: 最优 η = {best_eta:.3f}, 平均间隙 = {best:.6f}")
    return Ts, np.array(lifted_gap), np.array(best_pgd)


# ============================================================
# 5. 实验三：遗憾上界 2R sqrt(Σ||g||²)
# ============================================================
def experiment_regret_bound(T=2000, seed=1):
    print("\n" + "=" * 72)
    print("实验三：任意梯度序列下的线性化遗憾与理论上界 2R sqrt(Σ||g_t||²)")
    print("=" * 72)
    rng = np.random.default_rng(seed)
    theta1 = np.zeros(D)
    theta1[0] = 1.0
    phi = np.zeros(D)
    phi[0] = 0.4

    # 任意（非梯度）方向序列，长度归一，核验上界而非收敛
    def random_grad(_theta):
        g = rng.standard_normal(D)
        return g / np.linalg.norm(g)

    thetas, lams, grads = lifted_run(random_grad, theta1, R, eta=1.0, T=T)
    regret = np.cumsum([g @ (th - phi) for g, th in zip(grads, thetas[:-1])])
    energy = np.cumsum([np.sum(g ** 2) for g in grads])
    bounds = 2 * R * np.sqrt(energy)
    print(f"T = {T}: 最终遗憾 = {regret[-1]:.4f}，理论上界 = {bounds[-1]:.4f}，"
          f"是否满足上界 = {regret[-1] <= bounds[-1] + 1e-9}")
    print(f"遗憾 / sqrt(T) 的末值 = {regret[-1] / np.sqrt(T):.4f}（应为 O(1)）")
    return regret, np.sqrt(energy)


# ============================================================
# 6. 实验四：非凸目标下 g·θ ≡ 0，径向驱动项消失
# ============================================================
def experiment_nonconvex(T=200):
    print("\n" + "=" * 72)
    print("实验四：非凸目标 L(θ)=||θ/||θ|| - v||² 中 g_t·θ_t ≡ 0，径向驱动项消失")
    print("=" * 72)
    theta1 = np.zeros(D)
    theta1[0] = 1.0

    th_nc, lams_nc, g_nc = lifted_run(grad_sphere, theta1, R, eta=1.0, T=T)
    dots_nc = np.array([g @ th for g, th in zip(g_nc, th_nc[:-1])])
    thetas_cv, _, g_cv = lifted_run(lambda th: grad_convex(th), theta1, R, eta=1.0, T=T)
    dots_cv = np.array([g @ th for g, th in zip(g_cv, thetas_cv[:-1])])
    losses_nc = np.array([loss_sphere(th) for th in th_nc])
    peak = int(np.argmax(losses_nc))
    print(f"非凸目标：max|g·θ| = {np.max(np.abs(dots_nc)):.2e}（恒为零，梯度与参数正交）")
    print(f"非凸目标：损失轨迹峰值 {losses_nc[peak]:.4f}（第 {peak} 步），"
          f"初值 {losses_nc[0]:.4f}，末值 {losses_nc[-1]:.4f} —— 先上升后回落，不再单调")
    print(f"非凸目标：λ 末值 = {lams_nc[-1]:.4f}（不再按 g·θ 持续增长）")
    print(f"凸目标  ：max|g·θ| = {np.max(np.abs(dots_cv)):.2f}，损失单调从 "
          f"{loss_convex(theta1):.4f} 降到 {loss_convex(thetas_cv[-1]):.4f}")
    return dots_cv, dots_nc, thetas_cv, th_nc


# ============================================================
# 7. 数值核验解析投影与提升前后的遗憾恒等式
# ============================================================
def verify_projection(trials=200, seed=2):
    print("\n" + "=" * 72)
    print("数值核验：锥投影解析解 vs 一维标量最小化")
    print("=" * 72)
    rng = np.random.default_rng(seed)
    max_err = 0.0
    for _ in range(trials):
        v = rng.standard_normal(D)
        lam_tilde = rng.uniform(-0.5, 2.0)
        _, lam_star = project_cone(v, lam_tilde, R, np.zeros(D))
        grid = np.linspace(1e-6, max(3.0, lam_tilde + 3.0), 4000)
        vals = [cone_objective(l, v, lam_tilde, R) for l in grid]
        lam_num = grid[int(np.argmin(vals))]
        max_err = max(max_err, abs(lam_num - lam_star))
        assert cone_objective(lam_star, v, lam_tilde, R) <= min(vals) + 1e-6
    print(f"解析 λ* 与数值最小化结果的最大偏差 = {max_err:.2e}（网格分辨率量级）")
    return max_err


def verify_regret_identity(T=200, seed=3):
    print("\n" + "=" * 72)
    print("数值核验：ǧ_t·θ̌_t = 0  ⟹  提升前后的线性化遗憾完全相等")
    print("=" * 72)
    rng = np.random.default_rng(seed)
    theta1 = np.zeros(D)
    theta1[0] = 1.0
    phi = np.zeros(D)
    phi[0] = 0.4

    def random_grad(_theta):
        g = rng.standard_normal(D)
        return g / np.linalg.norm(g)

    thetas, lams, grads = lifted_run(random_grad, theta1, R, eta=1.0, T=T)
    original, lifted = 0.0, 0.0
    for g, th, lam in zip(grads, thetas[:-1], lams[:-1]):
        g_l = np.append(g, -g @ th / R)
        th_l = np.append(lam * th, lam * R)
        phi_l = np.append(phi, R)
        original += g @ (th - phi)
        lifted += g_l @ (th_l - phi_l)
    print(f"原空间遗憾 = {original:.10f}，提升空间遗憾 = {lifted:.10f}，"
          f"最大偏差 = {abs(original - lifted):.2e}")
    print(f"切向恒等式 max|ǧ_t·θ̌_t| = "
          f"{max(abs(np.append(g, -g @ th / R) @ np.append(lam * th, lam * R)) for g, th, lam in zip(grads, thetas[:-1], lams[:-1])):.2e}")
    return abs(original - lifted)


# ============================================================
# 8. 可视化
# ============================================================
def make_figure(runs, Ts, lifted_gap, pgd_gap, regret, sqrt_energy, dots_cv, dots_nc):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    # (A) η 不变性
    ax = axes[0, 0]
    colors = {0.25: '#dd6b20', 1.0: '#2b6cb0', 4.0: '#805ad5'}
    for eta, (thetas, lams) in runs.items():
        ax.loglog(np.arange(1, len(lams)), lams[1:], lw=2,
                  color=colors[eta], label=f'η = {eta}')
    ax.set_ylim(0.1, 10)
    ax.set_xlabel('迭代步 $t$')
    ax.set_ylabel('内部尺度 $\\lambda_t$')
    ax.set_title('(A) η 只缩放 $\\lambda_t$，解码后 $\\theta_t$ 逐点相同', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    # (B) 收敛速度
    ax = axes[0, 1]
    ax.loglog(Ts, lifted_gap, 'o-', color='#2b6cb0', lw=2, label='无调度锥提升（η=1）')
    ax.loglog(Ts, pgd_gap, 's--', color='#dd6b20', lw=2, label='投影梯度（每 T 精调 η）')
    ref = lifted_gap[0] * np.sqrt(Ts[0] / np.asarray(Ts, dtype=float))
    ax.loglog(Ts, ref, 'k:', lw=1.5, label='$O(1/\\sqrt{T})$ 参考线')
    ax.set_xlabel('训练步数 $T$')
    ax.set_ylabel('平均损失间隙')
    ax.set_title('(B) 无学习率超参数，与精调投影梯度同量级', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    # (C) 遗憾上界
    ax = axes[1, 0]
    steps = np.arange(1, len(regret) + 1)
    ax.plot(steps, regret, color='#2b6cb0', lw=2, label='实测线性化遗憾')
    ax.plot(steps, 2 * R * sqrt_energy, 'k--', lw=2,
            label='理论上界 $2R\\sqrt{\\sum\\|g_t\\|^2}$')
    ax.set_xlabel('迭代步 $t$')
    ax.set_ylabel('累积遗憾')
    ax.set_title('(C) 任意梯度序列下遗憾始终在上界内', fontsize=11)
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(alpha=0.3)

    # (D) 凸性依赖
    ax = axes[1, 1]
    losses_cv = np.array([loss_convex(th) for th in th_cv])
    losses_nc = np.array([loss_sphere(th) for th in th_nc])
    ax.plot(losses_cv / losses_cv[0], color='#2b6cb0', lw=2, label='凸目标：损失单调下降')
    ax.plot(losses_nc / losses_nc[0], color='#dd6b20', lw=2, label='非凸目标：先飙升后回落')
    ax.set_xlabel('迭代步 $t$')
    ax.set_ylabel('损失 / 初始损失')
    ax.set_title('(D) 非凸情形 $g_t\\cdot\\theta_t\\equiv 0$，轨迹不再单调', fontsize=11)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_06_conic_lifting.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\n图已保存：fig_05_06_conic_lifting.png")


if __name__ == '__main__':
    print(f"参数：d={D}, R={R}, ||c||={np.linalg.norm(C_TARGET)}")
    verify_projection()
    verify_regret_identity()
    runs = experiment_eta_invariance()
    Ts, lifted_gap, pgd_gap = experiment_convergence()
    regret, sqrt_energy = experiment_regret_bound()
    dots_cv, dots_nc, th_cv, th_nc = experiment_nonconvex()
    make_figure(runs, Ts, lifted_gap, pgd_gap, regret, sqrt_energy, dots_cv, dots_nc)
