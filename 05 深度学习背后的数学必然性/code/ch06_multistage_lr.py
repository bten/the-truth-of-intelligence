"""
多阶段训练的学习率：等效步数与 minimax 调度 —— 数值验证

参考：苏剑林《让炼丹更科学一些（八）：多阶段训练的学习率》
      https://spaces.ac.cn/archives/11879

核心结论：
1. 经典界（R 为初始距离、G 为梯度上界）：
       f_T(η) = R²/(2Ση_t) + G²(Ση_t²)/(2Ση_t)
   在常数学习率 η* = R/(G√T) 处取最小值 f*_T = RG/√T，最优 η* 依赖 T。

2. 两阶段“贪心”：第一阶段按 T1 调到最优，续训时第二阶段取
       η*(2) = R/(G√T#2),  T#2 = [T2 + √(T1(2T2 - T1))]/2
   即等效步数亏损；T2 = 2T1 时 T#2 ≈ 1.866T1，T2→∞ 时 T#2/T2→1/2。

3. 两阶段“计划”（minimax）：
       min_η max_{T∈{T1,T2}} f_T(η)/f*_T
   无量纲化后是两球相交问题，最优
       m* = 2/√(4 - (1-√τ)²),  τ = T1/T2
       η*(1) = m*R/(2G)(1/√T1 + 1/√T2),  η*(2) = m*R/(G√T2)
   等效步数
       T#1 = T1(3-√τ)/(1+√τ),  T#2 = T2[1 - (1-√τ)²/4]
   τ=1/2 时 T#1≈1.343T1、T#2≈0.979T2，两阶段相对损失都等于 m*。

本脚本验证：最优常数学习率公式；贪心解的二阶段最优与等效步数；
minimax 闭式解与二维数值搜索一致；两种策略的等效步数曲线与极限。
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

R = 1.0
G = 1.0
T1 = 100
T2 = 200


def f_T(etas, R=1.0, G=1.0):
    etas = np.asarray(etas, dtype=float)
    s1 = etas.sum()
    s2 = (etas ** 2).sum()
    return R ** 2 / (2 * s1) + G ** 2 * s2 / (2 * s1)


def f_star(T, R=1.0, G=1.0):
    return R * G / np.sqrt(T)


# ============================================================
# 1. 经典结论：最优常数学习率依赖 T
# ============================================================
def verify_single_stage():
    print("[1] 单阶段最优常数学习率")
    for T in [10, 100, 1000]:
        eta_star = R / (G * np.sqrt(T))
        grid = np.geomspace(eta_star / 100, eta_star * 100, 20001)
        vals = [f_T(np.full(T, e), R, G) for e in grid]
        best = grid[int(np.argmin(vals))]
        print(f"  T={T:>5}: 理论 η*={eta_star:.6f}, 网格最优={best:.6f}, "
              f"相对偏差={abs(best - eta_star) / eta_star:.2e}, "
              f"f*={f_star(T):.6f}")
    return [10, 100, 1000]


# ============================================================
# 2. 贪心两阶段：η2 的最优值与等效步数
# ============================================================
def greedy_effective(T1, T2):
    """给定第一阶段最优 η1，求第二阶段常数 η2 的最优值"""
    eta1 = R / (G * np.sqrt(T1))
    grid = np.geomspace(eta1 / 50, eta1 * 50, 40001)
    best_eta, best_f = None, np.inf
    for e2 in grid:
        etas = np.concatenate([np.full(T1, eta1), np.full(T2 - T1, e2)])
        val = f_T(etas, R, G)
        if val < best_f:
            best_f, best_eta = val, e2
    t_eff_theory = 0.5 * T2 + 0.5 * np.sqrt(T1 * (2 * T2 - T1))
    eta2_theory = R / (G * np.sqrt(t_eff_theory))
    print(f"\n[2] 贪心两阶段 T1={T1}, T2={T2}")
    print(f"  网格最优 η2={best_eta:.6f}, 理论 η2=R/(G√T#2)={eta2_theory:.6f}, "
          f"相对偏差={abs(best_eta - eta2_theory) / eta2_theory:.2e}")
    print(f"  等效步数 T#2={t_eff_theory:.3f} (T#2/T2={t_eff_theory / T2:.4f})")
    return eta2_theory, t_eff_theory


# ============================================================
# 3. minimax 闭式解 vs 二维数值搜索
# ============================================================
def m_star(tau):
    return 2.0 / np.sqrt(4.0 - (1.0 - np.sqrt(tau)) ** 2)


def minimax_numeric(tau, n=121):
    """固定 T1=100，T2=T1/τ；对 (η1,η2) 做“外层扫描 + 内层三分”搜索"""
    T1_, T2_ = 100, int(round(100 / tau))
    fs1, fs2 = f_star(T1_), f_star(T2_)

    def ratio2(a, b):
        eta1 = a * R / (G * np.sqrt(T1_))
        eta2 = b * R / (G * np.sqrt(T2_))
        etas = np.concatenate([np.full(T1_, eta1), np.full(T2_ - T1_, eta2)])
        return f_T(etas, R, G) / fs2

    best_m = np.inf
    for a in np.linspace(0.5, 3.0, n):
        eta1 = a * R / (G * np.sqrt(T1_))
        r1 = f_T(np.full(T1_, eta1), R, G) / fs1
        # 内层：对 log(b) 三分搜索（f 关于 b 单峰）
        lo, hi = np.log(0.1), np.log(10.0)
        for _ in range(200):
            m1 = lo + (hi - lo) / 3
            m2 = hi - (hi - lo) / 3
            if ratio2(a, np.exp(m1)) < ratio2(a, np.exp(m2)):
                hi = m2
            else:
                lo = m1
        best_m = min(best_m, max(r1, ratio2(a, np.exp((lo + hi) / 2))))
    return best_m, T1_, T2_


def verify_minimax():
    print("\n[3] minimax 闭式解 vs 数值搜索")
    rows = []
    for tau in [0.1, 0.25, 0.5, 0.75, 0.9]:
        T1_ = 100
        T2_ = int(round(T1_ / tau))
        tau_real = T1_ / T2_
        m_num, _, _ = minimax_numeric(tau_real)
        m_theory = m_star(tau_real)
        rows.append((tau_real, m_num, m_theory))
        print(f"  τ={tau_real:.3f}: 数值 m={m_num:.5f}, 闭式 m*={m_theory:.5f}, "
              f"相对偏差={abs(m_num - m_theory) / m_theory:.2e}")
    return rows


# ============================================================
# 4. 等效步数曲线
# ============================================================
def effective_curves():
    taus = np.linspace(0.01, 0.99, 200)
    greedy = 0.5 + 0.5 * np.sqrt(taus * (2 - taus))
    mm_t2 = 1 - (1 - np.sqrt(taus)) ** 2 / 4
    mm_t1 = (3 - np.sqrt(taus)) / (1 + np.sqrt(taus))
    print(f"\n[4] τ=0.5：贪心 T#2/T2={0.5 + 0.5 * np.sqrt(0.5 * 1.5):.4f}, "
          f"minimax T#2/T2={1 - (1 - np.sqrt(0.5)) ** 2 / 4:.4f}, "
          f"minimax T#1/T1={(3 - np.sqrt(0.5)) / (1 + np.sqrt(0.5)):.4f}")
    print(f"    τ→0 理论极限：贪心 T#2/T2→0.5, minimax T#2/T2→0.75；"
          f"τ=0.01 时分别为 {greedy[0]:.4f} / {mm_t2[0]:.4f}")
    return taus, greedy, mm_t1, mm_t2


def make_figure(taus, greedy, mm_t1, mm_t2, rows):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (A) 绝对尺度：最优学习率随 T 左移
    ax = axes[0, 0]
    for T in [10, 100, 1000]:
        e_star = R / (G * np.sqrt(T))
        etas = np.geomspace(1e-3, 1.0, 500)
        vals = [f_T(np.full(T, e), R, G) for e in etas]
        ax.loglog(etas, vals, lw=2, label=f'T={T}')
        ax.scatter([e_star], [f_star(T)], color='r', zorder=5, s=30)
    ax.set_xlabel('常数学习率 $\\eta$')
    ax.set_ylabel('$f_T(\\eta)$')
    ax.set_title('(A) 最优 $\\eta^*=R/(G\\sqrt{T})$ 随 T 左移（红点为最优点）',
                 fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    # (B) 等效步数：贪心 vs minimax
    ax = axes[0, 1]
    ax.plot(taus, greedy, lw=2, label='贪心 $T^\\#_2/T_2$')
    ax.plot(taus, mm_t2, lw=2, label='minimax $T^\\#_2/T_2$')
    ax.axhline(0.5, color='gray', ls=':', lw=1)
    ax.axhline(0.75, color='gray', ls=':', lw=1)
    ax.set_xlabel('阶段占比 $\\tau=T_1/T_2$')
    ax.set_ylabel('等效步数比')
    ax.set_title('(B) 终点等效步数：minimax 亏损更少', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # (C) minimax 第一阶段等效步数
    ax = axes[1, 0]
    ax.plot(taus, mm_t1, lw=2, color='#2b6cb0')
    ax.scatter([0.5], [(3 - np.sqrt(0.5)) / (1 + np.sqrt(0.5))],
               color='r', zorder=5)
    ax.annotate('τ=0.5: 1.343',
                xy=(0.5, (3 - np.sqrt(0.5)) / (1 + np.sqrt(0.5))),
                xytext=(0.55, 1.30), fontsize=9,
                arrowprops=dict(arrowstyle='->', color='r'))
    ax.set_xlabel('阶段占比 $\\tau=T_1/T_2$')
    ax.set_ylabel('$T^\\#_1/T_1$')
    ax.set_title('(C) 第一阶段应按“更大步数”设学习率', fontsize=11)
    ax.grid(alpha=0.3)

    # (D) 闭式 m* vs 数值搜索
    ax = axes[1, 1]
    taus_rows = [r[0] for r in rows]
    ax.plot(taus_rows, [r[1] for r in rows], 'o', ms=7,
            label='二维网格搜索')
    tt = np.linspace(0.05, 0.95, 300)
    ax.plot(tt, m_star(tt), '-', lw=2, label='闭式 $m^*$')
    ax.set_xlabel('阶段占比 $\\tau=T_1/T_2$')
    ax.set_ylabel('最优相对损失 $m^*$')
    ax.set_title('(D) minimax 闭式解与数值搜索吻合', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_06_multistage_lr.png', dpi=150, bbox_inches='tight')
    print("\n图已保存：fig_05_06_multistage_lr.png")


if __name__ == '__main__':
    verify_single_stage()
    greedy_effective(T1, T2)
    rows = verify_minimax()
    taus, greedy, mm_t1, mm_t2 = effective_curves()
    make_figure(taus, greedy, mm_t1, mm_t2, rows)
