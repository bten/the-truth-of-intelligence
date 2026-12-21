"""
最佳学习率调度的变分估计：数值验证

参考：
- 苏剑林《最佳学习率调度的变分估计》https://spaces.ac.cn/archives/12010
- 《Your LR Schedule May Not Be Principled: Effective Learning Rate Scheduling
   in Weight-Normalized Training》https://arxiv.org/abs/2610.40362

核心结论：
1. Weight Norm (WN) 更新
       θ_{t+1} = γ · (θ_t + η_t u_t) / ||θ_t + η_t u_t||
   在 θ_t·u_t = 0、||u_t|| = μ、b = μ²/(2γ²) 下，按 η_t 展开到二阶：
       θ_{t+1} ≈ (1 - b η_t²) θ_t + η_t u_t
   —— WN 的归一化隐含了 Weight Decay。

2. 用 x_t = θ_t·θ* 度量与终点的对齐程度，并假设 u_t·θ* = a 为常数，则
       ẋ_t = a η_t - b η_t² x_t
   最大化 x_T 的变分问题，其最优解是逆平方根衰减
       η_t* = η_0 / sqrt(1 + 2 b η_0² t),   η_0 = a / (2 b x_0)
   此时 x_t 恰好贴住变分上界 x_t = sqrt(x_0² + a² t / (2b))。

3. 一般 a_t 时：x_t* = sqrt(x_0² + (1/2b) ∫_0^t a_s² ds)，η_t* = a_t/(2b x_t*)。

4. 无 WN 的损失视角（ℓ∞(η)=ℓ∞(0)+αη）给出同型变分问题
       ẋ_t = αβ η_t² - 2β η_t x_t
   最优解是倒数衰减 η_t* = η_0/(1 + c t)，并使 x_T 达到下界
       x_T ≥ 1 / (1/x_0 + β² T / (αβ))。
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
# 1. 一维约化：WN 更新 → 标量 ODE
# ============================================================
GAMMA = 1.0          # WN 设定的模长 γ
MU = 1.0             # 更新量模长 μ
B_COEF = MU ** 2 / (2 * GAMMA ** 2)   # b = μ²/(2γ²)
A_RATE = 0.2         # 假设 u_t·θ* = a（常数）
X0 = 0.5             # 初始对齐度 x0 = θ0·θ*
T_HORIZON = 100.0    # 训练时长
ETA0_STAR = A_RATE / (2 * B_COEF * X0)   # 变分最优初值 η0 = a/(2b x0)


def integrate(schedule, rhs, x0, T, dt=0.002):
    """显式 Euler 积分一维 ODE，schedule 为 η(t)。"""
    n = int(T / dt)
    ts = np.linspace(0.0, T, n + 1)
    xs = np.zeros(n + 1)
    xs[0] = x0
    x = x0
    for i in range(n):
        eta = schedule(ts[i])
        x = x + dt * rhs(x, eta)
        xs[i + 1] = x
    return ts, xs


def rhs_wn(x, eta):
    return A_RATE * eta - B_COEF * eta * eta * x


def rhs_loss(x, eta):
    # 损失视角：ẋ = αβ η² - 2β η x
    return ALPHA_L * BETA_L * eta * eta - 2 * BETA_L * eta * x


def make_schedules(eta0, T):
    """四种调度：常数、余弦、线性、逆平方根。"""
    return {
        '常数 η0': lambda t: eta0,
        '余弦衰减': lambda t: eta0 * 0.5 * (1 + np.cos(np.pi * t / T)),
        '线性衰减': lambda t: eta0 * max(0.0, 1 - t / T),
        '逆平方根 (本文)': lambda t: eta0 / np.sqrt(1 + 2 * B_COEF * eta0 ** 2 * t),
    }


def verify_quadratic_approximation(n_trials=200):
    """验证 (1-bη²)θ+ηu 是 WN 精确更新的二阶近似（误差 ∝ η³）。"""
    print("\n" + "=" * 70)
    print("1. 验证 WN 更新的一维二阶近似误差 ∝ η³")
    print("=" * 70)
    rng = np.random.default_rng(0)
    etas = np.logspace(-2, -0.5, 12)
    errors = []
    for eta in etas:
        err = 0.0
        for _ in range(n_trials):
            theta = rng.standard_normal(3)
            theta = GAMMA * theta / np.linalg.norm(theta)
            # 构造一个与 theta 正交的 u，且 ||u|| = μ
            v = rng.standard_normal(3)
            u = v - (v @ theta) / GAMMA ** 2 * theta
            u = MU * u / np.linalg.norm(u)
            exact = GAMMA * (theta + eta * u) / np.linalg.norm(theta + eta * u)
            approx = (1 - B_COEF * eta ** 2) * theta + eta * u
            err = max(err, np.linalg.norm(exact - approx))
        errors.append(err)
    slope = np.polyfit(np.log(etas), np.log(errors), 1)[0]
    print(f"拟合斜率 d(log error)/d(log η) = {slope:.3f}  (理论值 ≈ 3)")
    print(f"验证结果：{'通过' if 2.7 < slope < 3.3 else '偏差较大'}")
    return etas, np.array(errors)


# ============================================================
# 2. 主实验
# ============================================================
def run_wn_ode():
    print("\n" + "=" * 70)
    print("2. WN 约化 ODE：不同调度的对齐度 x_T（理论上界见末行）")
    print("=" * 70)
    scheds = make_schedules(ETA0_STAR, T_HORIZON)
    curves = {}
    for name, sched in scheds.items():
        ts, xs = integrate(sched, rhs_wn, X0, T_HORIZON)
        curves[name] = (ts, xs)
        print(f"{name:<16s} x_T = {xs[-1]:.6f}")
    # 变分上界
    ts = curves['常数 η0'][0]
    envelope = np.sqrt(X0 ** 2 + A_RATE ** 2 * ts / (2 * B_COEF))
    print(f"{'变分上界':<16s} x_T = {envelope[-1]:.6f}  (η0* = {ETA0_STAR:.4f})")
    return curves, ts, envelope


def run_eta0_scan():
    """固定逆平方根形状，扫描 η0，验证理论初值使 x_T 最大。"""
    print("\n" + "=" * 70)
    print("3. 有限视野最优性：扫描逆平方根调度的初值 η0")
    print("=" * 70)
    grid = np.linspace(0.02, 1.5, 120)
    finals = []
    for eta0 in grid:
        sched = lambda t, e=eta0: e / np.sqrt(1 + 2 * B_COEF * e ** 2 * t)
        _, xs = integrate(sched, rhs_wn, X0, T_HORIZON, dt=0.01)
        finals.append(xs[-1])
    finals = np.array(finals)
    best = int(np.argmax(finals))
    print(f"扫描最优 η0 = {grid[best]:.4f}，x_T = {finals[best]:.6f}")
    print(f"理论最优 η0* = {ETA0_STAR:.4f}，二者相对偏差 = "
          f"{abs(grid[best] - ETA0_STAR) / ETA0_STAR * 100:.2f}%")
    print(f"验证结果：{'通过' if abs(grid[best] - ETA0_STAR) / ETA0_STAR < 0.05 else '偏差较大'}")
    return grid, finals


# ============================================================
# 3. 损失视角：倒数衰减
# ============================================================
ALPHA_L = 0.5
BETA_L = 0.2
X0_L = 1.0
T_L = 10.0
ETA0_L = X0_L / ALPHA_L                    # 最优初值 η0 = x0/α
C_L = BETA_L * X0_L / ALPHA_L              # 倒数衰减系数 c = β x0/α
BOUND_L = 1.0 / (1.0 / X0_L + BETA_L ** 2 * T_L / (ALPHA_L * BETA_L))


def run_loss_ode():
    print("\n" + "=" * 70)
    print("4. 损失视角 ODE：不同调度的最终损失 x_T（理论下界见末行）")
    print("=" * 70)
    schedules = {
        '常数 η0': lambda t: ETA0_L,
        '余弦衰减': lambda t: ETA0_L * 0.5 * (1 + np.cos(np.pi * t / T_L)),
        '线性衰减': lambda t: ETA0_L * max(0.0, 1 - t / T_L),
        '倒数衰减 (本文)': lambda t: ETA0_L / (1 + C_L * t),
    }
    curves = {}
    for name, sched in schedules.items():
        ts, xs = integrate(sched, rhs_loss, X0_L, T_L)
        curves[name] = (ts, xs)
        print(f"{name:<16s} x_T = {xs[-1]:.6f}")
    print(f"{'理论下界':<16s} x_T ≥ {BOUND_L:.6f}")
    return curves


# ============================================================
# 4. 可视化
# ============================================================
def make_figure(wn_curves, ts_env, envelope, grid, finals, loss_curves,
                apx_etas, apx_errors):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    colors = {
        '常数 η0': '#a0aec0',
        '余弦衰减': '#dd6b20',
        '线性衰减': '#805ad5',
        '逆平方根 (本文)': '#2b6cb0',
        '倒数衰减 (本文)': '#2b6cb0',
    }

    # (A) WN ODE 轨迹
    ax = axes[0, 0]
    for name, (ts, xs) in wn_curves.items():
        ax.plot(ts, xs, lw=2, color=colors[name], label=name)
    ax.plot(ts_env, envelope, 'k--', lw=1.5, label='变分上界 $\\sqrt{x_0^2+a^2t/(2b)}$')
    ax.set_xlabel('训练时间 $t$')
    ax.set_ylabel('对齐度 $x_t=\\theta_t\\cdot\\theta^*$')
    ax.set_title('(A) 逆平方根调度恰好贴住变分上界', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # (B) 调度形状
    ax = axes[0, 1]
    scheds = make_schedules(ETA0_STAR, T_HORIZON)
    for name, sched in scheds.items():
        etas = [sched(t) for t in ts_env]
        ax.plot(ts_env, etas, lw=2, color=colors[name], label=name)
    ax.set_xlabel('训练时间 $t$')
    ax.set_ylabel('学习率 $\\eta_t$')
    ax.set_title('(B) 把“训练直觉”翻译成调度形状', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # (C) η0 扫描
    ax = axes[1, 0]
    ax.plot(grid, finals, color='#2b6cb0', lw=2)
    ax.axvline(ETA0_STAR, color='r', ls='--', lw=1.5,
               label=f'理论 $\\eta_0^*$={ETA0_STAR:.2f}')
    best = int(np.argmin(np.abs(grid - ETA0_STAR)))
    ax.scatter([grid[best]], [finals[best]], color='r', zorder=5)
    ax.set_xlabel('逆平方根调度初值 $\\eta_0$')
    ax.set_ylabel('最终对齐度 $x_T$')
    ax.set_title('(C) 有限视野最优性：理论 $\\eta_0^*$ 处取最大', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # (D) 损失视角
    ax = axes[1, 1]
    for name, (ts, xs) in loss_curves.items():
        ax.semilogy(ts, xs, lw=2, color=colors[name], label=name)
    ts_l = loss_curves['常数 η0'][0]
    ax.semilogy(ts_l, np.full_like(ts_l, BOUND_L), 'k--', lw=1.5,
                label=f'理论下界 {BOUND_L:.2f}')
    ax.set_xlabel('训练时间 $t$')
    ax.set_ylabel('损失残差 $x_t=\\ell_t-\\ell_\\infty(0)$')
    ax.set_title('(D) 损失视角：倒数衰减贴住变分下界', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_lr_schedule_variational.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\n图已保存：fig_05_06_lr_schedule_variational.png")


if __name__ == '__main__':
    print(f"参数：γ={GAMMA}, μ={MU}, b={B_COEF}, a={A_RATE}, x0={X0}, T={T_HORIZON}")
    apx_etas, apx_errors = verify_quadratic_approximation()
    wn_curves, ts_env, envelope = run_wn_ode()
    grid, finals = run_eta0_scan()
    loss_curves = run_loss_ode()
    make_figure(wn_curves, ts_env, envelope, grid, finals, loss_curves,
                apx_etas, apx_errors)
