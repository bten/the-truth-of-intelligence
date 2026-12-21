"""
如何让 GDN2 更稳定一些：更新矩阵谱范数的解析式与两条修补 —— 数值验证

参考：苏剑林《如何让GDN2更稳定一些？》
      https://spaces.ac.cn/archives/11945

核心结论：
1. GDN2 的递归为 S_t = S_{t-1} D_t (I - η_t j_t k_t^T) + η_t v_t k_t^T。
   连乘积稳定要求 ||D_t (I - η_t j_t k_t^T)||_2 ≤ 1。由于 ||D_t||_2 ≤ 1，
   只需 ||I - η j k^T||_2 ≤ 1。

2. 对归一化的 j,k，记 c=j^T k，则
       ||I - η j k^T||_2 = (η + sqrt(η² - 4ηc + 4)) / 2.
   当 j≠k 且 η>0 时该值严格大于 1；等号只在 j=k 且 η≤2（或 η=0）时成立。
   即 GDN2 想扩展的“j≠k”区间内，稳定性没有理论保证。

3. 修补一（改 D）：DA ← min(D, 1/ρ) A，ρ=||A||_2。只裁剪 D 中大于 1/ρ 的
   对角元，改动面小，且 ρ 有闭式解、可 Token-wise 融合。

4. 修补二（改 j）：把 η 吸收进 j，令 ρ(j)=(||j||+sqrt(||j||²-4c+4))/2。
   在保持 j_*^T k = c 的前提下，要求 ρ ≤ 1/γ_max，解得
       ||j_*|| ≤ τ = (c-1)γ_max + 1/γ_max,
       λ* = min(1, sqrt((τ²-c²)/(||j||²-c²))),  j_* = ck + λ*(j-ck).
   γ_max=1 时 τ=c，j_*=ck，退化为 KDA——保底是个 KDA。

本脚本验证谱范数公式、非共线时必然失控、D 裁剪的充分性、j 修补的保界性，
以及连乘积在三种策略下的增长/有界行为。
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

RNG = np.random.default_rng(19)


def rho_formula(eta, c):
    return (eta + np.sqrt(np.maximum(eta ** 2 - 4 * eta * c + 4, 0))) / 2


def rho_numeric(eta, c, d=64):
    """构造归一化 j,k 使 j^T k = c，返回 ||I-ηjk^T||_2 的数值值"""
    k = RNG.standard_normal(d)
    k /= np.linalg.norm(k)
    perp = RNG.standard_normal(d)
    perp -= (perp @ k) * k
    perp /= np.linalg.norm(perp)
    j = c * k + np.sqrt(max(1 - c ** 2, 0)) * perp
    A = np.eye(d) - eta * np.outer(j, k)
    return np.linalg.svd(A, compute_uv=False)[0]


# ============================================================
# 1. 谱范数公式
# ============================================================
def verify_formula():
    err = 0.0
    cases = []
    for c in [-0.8, -0.3, 0.0, 0.4, 0.9, 1.0]:
        for eta in [0.2, 1.0, 1.8, 2.0, 3.0]:
            num = rho_numeric(eta, c)
            ana = float(rho_formula(eta, c))
            err = max(err, abs(num - ana))
            cases.append((c, eta, num, ana))
    print(f"[1] 谱范数公式：30 组 (c,η) 上最大误差 {err:.2e}")
    print(f"    c=1, η=2 → ρ={float(rho_formula(2.0, 1.0)):.6f}（KDA 临界）")
    print(f"    c=0.9, η=1 → ρ={float(rho_formula(1.0, 0.9)):.6f}（严格 >1）")
    return err


# ============================================================
# 2. D 裁剪的充分性
# ============================================================
def verify_D_clip(d=64, trials=3000):
    worst_before, worst_after = 0.0, 0.0
    for _ in range(trials):
        eta = RNG.uniform(0.1, 3.0)
        c = RNG.uniform(-1, 0.99)
        k = RNG.standard_normal(d)
        k /= np.linalg.norm(k)
        perp = RNG.standard_normal(d)
        perp -= (perp @ k) * k
        perp /= np.linalg.norm(perp)
        j = c * k + np.sqrt(max(1 - c ** 2, 0)) * perp
        A = np.eye(d) - eta * np.outer(j, k)
        rho = np.linalg.svd(A, compute_uv=False)[0]

        diag_D = RNG.uniform(0.0, 1.0, d)
        D = np.diag(diag_D)
        before = np.linalg.svd(D @ A, compute_uv=False)[0]
        diag_D2 = np.minimum(diag_D, 1.0 / rho)
        after = np.linalg.svd(np.diag(diag_D2) @ A, compute_uv=False)[0]
        worst_before = max(worst_before, before)
        worst_after = max(worst_after, after)
    print(f"\n[2] D 裁剪：裁剪前 max||DA||₂={worst_before:.4f}，"
          f"裁剪后 max||DA||₂={worst_after:.4f}（应 ≤1）")
    return worst_before, worst_after


# ============================================================
# 3. j 修补：j_* = ck + λ*(j-ck)
# ============================================================
def repair_j(j, k, c, gamma_max):
    tau = (c - 1) * gamma_max + 1.0 / gamma_max
    nj2, c2 = j @ j, c ** 2
    if tau <= c:
        lam = 0.0
    else:
        lam = min(1.0, np.sqrt(max(tau ** 2 - c2, 0) / max(nj2 - c2, 1e-12)))
    return c * k + lam * (j - c * k), lam, tau


def verify_j_repair():
    d = 8
    k = RNG.standard_normal(d)
    k /= np.linalg.norm(k)
    c = 0.5
    perp = RNG.standard_normal(d)
    perp -= (perp @ k) * k
    perp /= np.linalg.norm(perp)
    j = c * k + np.sqrt(1 - c ** 2) * perp       # 归一化 j

    print("\n[3] j 修补（c=0.5）")
    worst = 0.0
    for gamma in [1.0, 0.95, 0.9, 0.85]:
        j_star, lam, tau = repair_j(j, k, c, gamma)
        A = np.eye(d) - np.outer(j_star, k)
        rho = np.linalg.svd(A, compute_uv=False)[0]
        align = float(j_star @ k)
        worst = max(worst, rho - 1.0 / gamma)
        print(f"    γmax={gamma:.2f}: λ*={lam:.4f}, ||j_*||={np.linalg.norm(j_star):.4f},"
              f" ρ={rho:.4f} ≤ 1/γ={1/gamma:.4f}, j_*·k={align:.4f}")
    print(f"    最大越界量 {worst:.2e}（≤0 表示修补成立）")
    return j, k, c


# ============================================================
# 4. 连乘积：KDA / GDN2 / GDN2+D裁剪
# ============================================================
def chain_norms(steps=200, d=32, eta=1.0, c=-0.2):
    """取 c<0（j 与 k 反向），此时 A 有大于 1 的特征值，连乘积真正发散"""
    k = RNG.standard_normal(d)
    k /= np.linalg.norm(k)
    perp = RNG.standard_normal(d)
    perp -= (perp @ k) * k
    perp /= np.linalg.norm(perp)
    j = c * k + np.sqrt(1 - c ** 2) * perp

    # KDA：j=k（η≤2）
    A_kda = np.eye(d) - eta * np.outer(k, k)
    S = np.eye(d)
    kda = []
    for _ in range(steps):
        S = S @ A_kda
        kda.append(np.linalg.svd(S, compute_uv=False)[0])

    # GDN2：j≠k，D=I
    A = np.eye(d) - eta * np.outer(j, k)
    rho = np.linalg.svd(A, compute_uv=False)[0]
    S = np.eye(d)
    gdn2 = []
    for _ in range(steps):
        S = S @ A
        gdn2.append(np.linalg.svd(S, compute_uv=False)[0])

    # GDN2 + D 裁剪：D=min(I,1/ρ)=I/ρ
    A_clip = A / rho
    S = np.eye(d)
    fixed = []
    for _ in range(steps):
        S = S @ A_clip
        fixed.append(np.linalg.svd(S, compute_uv=False)[0])

    print(f"\n[4] 200 步连乘积谱范数：KDA 末值={kda[-1]:.4f}，"
          f"GDN2 末值={gdn2[-1]:.3e}（ρ^t, ρ={rho:.4f}），"
          f"裁剪后末值={fixed[-1]:.4f}")
    return np.array(kda), np.array(gdn2), np.array(fixed)


def make_figure(j, k, c, kda, gdn2, fixed):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (A) ρ(c,η) 热图与 ρ=1 等值线
    ax = axes[0, 0]
    cs = np.linspace(-1, 1, 400)
    etas = np.linspace(0.01, 4, 400)
    C, E = np.meshgrid(cs, etas)
    R = rho_formula(E, C)
    im = ax.pcolormesh(C, E, R, shading='auto', cmap='viridis')
    ax.contour(C, E, R, levels=[1.0], colors='r', linewidths=2)
    ax.set_xlabel('$c=j^\\top k$')
    ax.set_ylabel('$\\eta$')
    ax.set_title('(A) $\\|I-\\eta jk^\\top\\|_2$（红线为 1）', fontsize=11)
    fig.colorbar(im, ax=ax)

    # (B) ρ 随 c 变化
    ax = axes[0, 1]
    for eta in [0.5, 1.0, 2.0, 3.0]:
        ax.plot(cs, rho_formula(eta, cs), lw=2, label=f'η={eta}')
    ax.axhline(1.0, color='k', ls='--', lw=1.2)
    ax.set_xlabel('$c=j^\\top k$')
    ax.set_ylabel('$\\rho$')
    ax.set_title('(B) 只要 $c<1$，谱范数就大于 1', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # (C) 连乘积
    ax = axes[1, 0]
    ax.semilogy(kda, lw=2, label='KDA（$j=k$, η≤2）')
    ax.semilogy(gdn2, lw=2, label='GDN2（$j\\neq k$, D=I）')
    ax.semilogy(fixed, lw=2, label='GDN2 + D 裁剪')
    ax.set_xlabel('递归步数')
    ax.set_ylabel('$\\|S_t\\|_2$')
    ax.set_title('(C) 连乘积稳定性：只有裁剪能封住增长', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    # (D) j 修补
    ax = axes[1, 1]
    gammas = np.linspace(0.5, 1.0, 200)
    norms = []
    for gamma in gammas:
        j_star, _, _ = repair_j(j, k, c, gamma)
        A = np.eye(len(j)) - np.outer(j_star, k)
        norms.append(np.linalg.svd(A, compute_uv=False)[0])
    ax.plot(gammas, norms, lw=2, label='修补后 $\\|I-j_*k^\\top\\|_2$')
    ax.plot(gammas, 1 / gammas, '--', lw=2, label='上限 $1/\\gamma_{\\max}$')
    ax.set_xlabel('$\\gamma_{\\max}$')
    ax.set_ylabel('谱范数')
    ax.set_title('(D) j 修补：刚好贴住 $1/\\gamma_{\\max}$ 上限', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_07_05_gdn2_stability.png', dpi=150, bbox_inches='tight')
    print("\n图已保存：fig_07_05_gdn2_stability.png")


if __name__ == '__main__':
    err = verify_formula()
    before, after = verify_D_clip()
    j, k, c = verify_j_repair()
    kda, gdn2, fixed = chain_norms()
    make_figure(j, k, c, kda, gdn2, fixed)
