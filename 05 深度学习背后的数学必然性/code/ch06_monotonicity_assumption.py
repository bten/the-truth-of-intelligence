"""
单调性假设的拆与补：动态学习率、单调修复与 Λ_T 收敛界 —— 数值验证

参考：苏剑林《让炼丹更科学一些（十）：单调性假设的拆与补》
      https://spaces.ac.cn/archives/11885

核心结论：
1. 去掉“常数学习率”假设：对 θ_{t+1}=θ_t-η_t H_t^{-1}g_t，加权平均收敛为
       Ση_t E[L(θ_t)-L(θ*)] / Ση_t
         ≤ E[ R²tr(H_T)/(2Ση_t) + Ση_t²||g_t||²_{H_t^{-1}}/(2Ση_t) ].
   终点收敛借助 ψ 轨迹：E[L(θ_T)-L(θ*)] ≤ (1/w_{1:T})Σ w_t E[g_t·(ψ_t-θ*)]，
   其中 ψ_{t+1}-ψ_t = w_{1:T}/w_{t+1:T}(θ_{t+1}-θ_t)，对应
       η_t = w_t w_{t+1:T}/w_{1:T}.
   若 w_t 为常数，则 η_t 线性衰减——这解释了 LR Decay 的通用性。

2. 去掉“H_t ⪰ H_{t-1}”假设：最小改动的修复为
       Ĥ_1=H_1,  Ĥ_t=Ĥ_{t-1}+[H_t-Ĥ_{t-1}]_+,
   它在所有满足 S ⪰ Ĥ_{t-1} 且 S ⪰ H_t 的半正定 S 中迹最小；
   对角情形即 Ĥ_t=max(Ĥ_{t-1},H_t)（AMSGrad）。

3. 回到源头：单调性只用于放缩
       ||θ_t-φ||²_{H_t-H_{t-1}} ≤ R²[λmax(H_t-H_{t-1})]_+,
   于是所有结论中的 R²tr(H_T) 都可替换为
       Λ_T = λmax(H_1) + Σ_{t≥2}[λmax(H_t-H_{t-1})]_+,
   且单调时 Λ_T ≤ tr(H_T)。但 Λ_T 线性增长会使上界不趋零，收敛无法保证。

本脚本验证：ψ 与 η 的对应关系；单调修复的最小性；三种 H 序列的 Λ_T 增长率，
以及 R²Λ_T/(2T) 是否趋零。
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

RNG = np.random.default_rng(11)


def psd_part(S):
    """[S]_+：特征值截断到非负"""
    w, V = np.linalg.eigh(S)
    return V @ np.diag(np.maximum(w, 0)) @ V.T


def repair_sequence(Hs):
    """Ĥ_t = Ĥ_{t-1} + [H_t - Ĥ_{t-1}]_+"""
    Hs_hat = [Hs[0]]
    for H in Hs[1:]:
        Hs_hat.append(Hs_hat[-1] + psd_part(H - Hs_hat[-1]))
    return Hs_hat


def lambda_T(Hs):
    """Λ_T = λmax(H_1) + Σ[λmax(H_t-H_{t-1})]_+"""
    val = np.linalg.eigvalsh(Hs[0]).max()
    for t in range(1, len(Hs)):
        d = np.linalg.eigvalsh(Hs[t] - Hs[t - 1]).max()
        val += max(d, 0.0)
    return float(val)


# ============================================================
# 1. ψ 轨迹与等效学习率 η_t = w_t w_{t+1:T} / w_{1:T}
# ============================================================
def verify_psi_relation(T=100, d=4, runs=400):
    """在凸二次型上验证终点收敛不等式 (8)（H=I，常数权重 w）"""
    rng = np.random.default_rng(3)
    A = 0.01 * np.diag(np.linspace(1.0, 4.0, d))
    w = np.ones(T)
    w_cum = np.cumsum(w[::-1])[::-1]
    etas = np.array([w[t] * w_cum[t + 1] / w_cum[0] if t + 1 < T else 0.0
                     for t in range(T)])

    lhs_all, rhs_all = [], []
    for _ in range(runs):
        theta = rng.standard_normal(d)
        psi = theta.copy()
        lhs_terms, rhs_terms = [], []
        for t in range(T):
            g = A @ theta + 0.3 * rng.standard_normal(d)
            rhs_terms.append(w[t] * (g @ psi))
            lhs_terms.append(0.0)
            theta = theta - etas[t] * g
            psi = psi - w[t] * g
        lhs_all.append(0.5 * theta @ A @ theta)
        rhs_all.append(np.sum(rhs_terms) / w_cum[0])

    lhs, rhs = np.mean(lhs_all), np.mean(rhs_all)
    print(f"[1] 常数权重下 η_t 线性衰减：η_1={etas[0]:.4f}, "
          f"η_(T-1)={etas[-2]:.4f}")
    print(f"    终点收敛验证：平均 L(θ_T)={lhs:.4f} ≤ 上界 {rhs:.4f}"
          f"（{'成立' if rhs >= lhs else '不成立'}）")
    return etas


# ============================================================
# 2. 单调修复：λmin(ΔH) 与迹最小性
# ============================================================
def verify_repair(T=12, d=3):
    rng = np.random.default_rng(5)
    Hs = []
    base = np.eye(d)
    for t in range(T):
        A = rng.standard_normal((d, d))
        H = base + 0.3 * (A @ A.T)
        if t in (4, 8):                  # 故意让预条件矩阵“退一步”
            H = 0.5 * Hs[-1] + 0.1 * np.eye(d)
        Hs.append(H)
    Hs_hat = repair_sequence(Hs)

    raw = [np.linalg.eigvalsh(Hs[t] - Hs[t - 1]).min() for t in range(1, T)]
    fixed = [np.linalg.eigvalsh(Hs_hat[t] - Hs_hat[t - 1]).min()
             for t in range(1, T)]
    print(f"\n[2] 单调修复：原始 λmin(ΔH) 最小值={min(raw):.4f}，"
          f"修复后最小值={min(fixed):.2e}")

    # 迹最小性：随机采样满足 S ⪰ Ĥ_{t-1} 且 S ⪰ H_t 的 S
    t = 4
    H_prev = Hs_hat[t - 1]
    Delta = Hs[t] - H_prev
    lam_max = np.linalg.eigvalsh(Delta).max()
    target = H_prev + psd_part(Delta)
    gaps = []
    for _ in range(3000):
        Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        eig = max(lam_max, 0.0) + rng.uniform(0, 2, d)   # 保证 N ⪰ 0 且 N ⪰ Δ
        S = H_prev + Q @ np.diag(eig) @ Q.T
        gaps.append(np.trace(S) - np.trace(target))
    gaps = np.array(gaps)
    print(f"    随机可行 S 的迹超额：最小 {gaps.min():.2e}，"
          f"最大 {gaps.max():.4f}（构造解 Ĥ 取到 0）")
    return raw, fixed, gaps


# ============================================================
# 3. Λ_T 增长率：AdaGrad / 缓慢单调 / 持续漂移
# ============================================================
def make_sequences(T=1600, d=4):
    rng = np.random.default_rng(21)
    # AdaGrad：累积二阶矩
    acc = np.zeros(d)
    Hs_ada = []
    for _ in range(T):
        g = rng.standard_normal(d)
        acc += g * g
        Hs_ada.append(np.diag(np.sqrt(acc) + 1e-6))
    # 缓慢单调：log 增长
    Hs_slow = [(1 + np.log(1 + t)) * np.eye(d) for t in range(T)]
    # 持续漂移：某一方向每步固定增长
    Hs_drift = []
    for t in range(T):
        H = np.eye(d).copy()
        H[0, 0] += 0.5 * t
        Hs_drift.append(H)
    return Hs_ada, Hs_slow, Hs_drift


def verify_lambda_growth(seqs, Ts):
    out = {}
    for name, Hs in seqs.items():
        vals = [lambda_T(Hs[:T]) for T in Ts]
        slope = np.polyfit(np.log(Ts), np.log(vals), 1)[0]
        out[name] = (vals, slope)
        print(f"[3] {name}: Λ_T = {vals[0]:.2f} → {vals[-1]:.2f}, "
              f"拟合斜率 {slope:.3f}")
    return out


def make_figure(etas, raw, fixed, gaps, Ts, growth):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (A) 等效学习率线性衰减
    ax = axes[0, 0]
    ax.plot(etas, lw=2, color='#2b6cb0')
    ax.set_xlabel('迭代步 $t$')
    ax.set_ylabel('$\\eta_t$')
    ax.set_title('(A) 常数权重 $w_t$ ⇒ 学习率线性衰减', fontsize=11)
    ax.grid(alpha=0.3)

    # (B) 单调修复
    ax = axes[0, 1]
    ax.plot(range(1, len(raw) + 1), raw, 'o--', lw=2, label='原始 $\\lambda_{\\min}(H_t-H_{t-1})$')
    ax.plot(range(1, len(fixed) + 1), fixed, 's-', lw=2,
            label='修复后 $\\lambda_{\\min}(\\hat H_t-\\hat H_{t-1})$')
    ax.axhline(0, color='k', lw=1)
    ax.set_xlabel('迭代步 $t$')
    ax.set_ylabel('最小特征值')
    ax.set_title('(B) 最小改动修复恢复单调性', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # (C) Λ_T 增长率
    ax = axes[1, 0]
    for name, (vals, slope) in growth.items():
        ax.loglog(Ts, vals, 'o-', lw=2, label=f'{name} (斜率≈{slope:.2f})')
    ax.set_xlabel('训练步数 $T$')
    ax.set_ylabel('$\\Lambda_T$')
    ax.set_title('(C) $\\Lambda_T$ 增长率决定收敛性', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    # (D) 收敛界项 R²Λ_T/(2T)
    ax = axes[1, 1]
    for name, (vals, slope) in growth.items():
        ax.loglog(Ts, np.array(vals) / (2 * np.array(Ts)), 'o-', lw=2,
                  label=name)
    ax.set_xlabel('训练步数 $T$')
    ax.set_ylabel('$\\Lambda_T/(2T)$（$R=1$）')
    ax.set_title('(D) 持续漂移使上界不趋零', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_monotonicity_assumption.png', dpi=150,
                bbox_inches='tight')
    print("\n图已保存：fig_05_06_monotonicity_assumption.png")


if __name__ == '__main__':
    etas = verify_psi_relation()
    raw, fixed, gaps = verify_repair()
    seqs = make_sequences()
    Ts = [50, 100, 200, 400, 800, 1600]
    growth = verify_lambda_growth(
        {'AdaGrad (∝√T)': seqs[0], '缓慢单调 (∝logT)': seqs[1],
         '持续漂移 (∝T)': seqs[2]}, Ts)
    make_figure(etas, raw, fixed, gaps, Ts, growth)
