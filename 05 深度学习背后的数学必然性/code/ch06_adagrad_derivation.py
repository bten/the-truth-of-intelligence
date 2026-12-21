"""
经典自适应梯度算法（AdaGrad）：从收敛上界到最优预条件矩阵 —— 数值验证

参考：苏剑林《让炼丹更科学一些（九）：经典自适应梯度算法》
      https://spaces.ac.cn/archives/11882

核心结论：
1. 对一般预条件更新 θ_{t+1} = θ_t - η H_t^{-1} g_t，标量恒等式需升级为
   矩阵版；取迹后得到 Mahalanobis 范数下的恒等式
       2η_t (θ_t-φ)·g_t
         = ||θ_t-φ||²_{H_t} - ||θ_{t+1}-φ||²_{H_t} + η_t²||g_t||²_{H_t^{-1}}
   其中 ||x||²_H = x^T H x。

2. 在 H_1 ⪯ ... ⪯ H_T 下，平均损失满足
       (1/T)Σ[L(θ_t)-L(θ*)]
         ≤ R²/(2Tη) tr(H_T) + (η/2T)Σ||g_t||²_{H_T^{-1}}
   取 H_t ≡ H 更优；令 η=R、Σ=Σ g_t g_t^T，最小化上界等价于
       min_{H⪰0} tr(H) + tr(Σ H^{-1})  ⇒  H* = Σ^{1/2}
   即“最优预条件子 = 梯度二阶矩的平方根”。

3. 因果化：Σ_t = Σ_{τ≤t} g_τ g_τ^T，H_t = Σ_t^{1/2}；对角近似即 AdaGrad：
       θ_{t+1} = θ_t - η g_t / sqrt(Σ_{τ≤t} g_τ⊙g_τ)
   EMA 替掉累加即 RMSProp（不再保证 H_t ⪰ H_{t-1}），再加动量即 Adam。

本脚本验证：Mahalanobis 恒等式；上界关于 H=cΣ^{1/2} 在 c=1 取最小；
对角近似的上界损失；以及 AdaGrad/RMSProp/Adam/全矩阵预条件在病态二次型上的差异。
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

RNG = np.random.default_rng(7)
DIM = 40


def maha(x, H):
    return float(np.sqrt(x @ H @ x) ** 2)


# ============================================================
# 1. Mahalanobis 恒等式
# ============================================================
def verify_identity(trials=200):
    max_err = 0.0
    for _ in range(trials):
        d = 6
        A = RNG.standard_normal((d, d))
        H = A @ A.T + 0.1 * np.eye(d)     # 正定
        theta = RNG.standard_normal(d)
        phi = RNG.standard_normal(d)
        g = RNG.standard_normal(d)
        eta = 0.1
        theta_next = theta - eta * np.linalg.solve(H, g)
        lhs = 2 * eta * (theta - phi) @ g
        rhs = (maha(theta - phi, H) - maha(theta_next - phi, H)
               + eta ** 2 * maha(g, np.linalg.inv(H)))
        max_err = max(max_err, abs(lhs - rhs))
    print(f"[1] Mahalanobis 恒等式最大误差：{max_err:.2e}")
    return max_err


# ============================================================
# 2. 最优预条件矩阵 H* = Σ^{1/2}
# ============================================================
def make_sigma(d=DIM, cond=100.0):
    Q, _ = np.linalg.qr(RNG.standard_normal((d, d)))
    eig = np.geomspace(1.0, cond, d)
    return Q @ np.diag(eig) @ Q.T


def verify_optimal_H():
    Sigma = make_sigma()
    S_half = np.linalg.eigh(Sigma)          # Σ = U Λ U^T
    w, U = S_half
    Sqrt = U @ np.diag(np.sqrt(w)) @ U.T
    InvSqrt = U @ np.diag(1 / np.sqrt(w)) @ U.T

    # 沿 H = c Σ^{1/2} 扫描目标 J(c)=tr(H)+tr(ΣH^{-1})
    def J_of(c):
        return c * np.trace(Sqrt) + np.trace(Sigma @ (InvSqrt / c))

    cs = np.geomspace(1e-3, 1e3, 400)
    Js = np.array([J_of(c) for c in cs])
    # 对数尺度三分搜索精确定位最小值
    lo, hi = np.log(1e-3), np.log(1e3)
    for _ in range(300):
        m1 = lo + (hi - lo) / 3
        m2 = hi - (hi - lo) / 3
        if J_of(np.exp(m1)) < J_of(np.exp(m2)):
            hi = m2
        else:
            lo = m1
    c_best = float(np.exp((lo + hi) / 2))
    J_best = J_of(c_best)
    J_star = 2 * np.sum(np.sqrt(w))

    # 对角近似与单位矩阵的同一目标值
    d = np.diag(Sigma)
    H_diag = np.diag(np.sqrt(d))
    J_diag = np.trace(H_diag) + np.trace(Sigma @ np.diag(1 / np.sqrt(d)))
    J_eye = np.trace(np.eye(DIM)) + np.trace(Sigma)

    print(f"[2] 最优 H*：搜索最优 c={c_best:.6f}（理论 1），"
          f"J={J_best:.4f}，闭式 2tr(Σ^1/2)={J_star:.4f}")
    print(f"    对角近似 J={J_diag:.4f}，单位矩阵 J={J_eye:.4f}")
    return cs, Js, J_star, J_diag, J_eye


# ============================================================
# 3. 病态二次型上的优化器对比
# ============================================================
def run_optimizers(d=DIM, steps=600, eta=0.05, noise=0.3):
    Q, _ = np.linalg.qr(RNG.standard_normal((d, d)))
    eig = np.geomspace(1.0, 30.0, d)
    A = Q @ np.diag(eig) @ Q.T
    theta0 = RNG.standard_normal(d)

    def loss(th):
        return 0.5 * th @ A @ th

    def grad(th):
        return A @ th + noise * RNG.standard_normal(d)   # 随机梯度

    def smooth(x, w=10):
        kernel = np.ones(w) / w
        return np.convolve(x, kernel, mode='valid')

    curves = {}

    # SGD
    th = theta0.copy()
    hist = []
    for _ in range(steps):
        hist.append(loss(th))
        th = th - eta * grad(th)
    curves['SGD'] = smooth(np.array(hist))

    # AdaGrad（对角累加）
    th = theta0.copy()
    acc = np.zeros(d)
    hist = []
    for _ in range(steps):
        hist.append(loss(th))
        g = grad(th)
        acc += g * g
        th = th - eta * g / (np.sqrt(acc) + 1e-8)
    curves['AdaGrad'] = smooth(np.array(hist))

    # RMSProp
    th = theta0.copy()
    v = np.zeros(d)
    hist = []
    for _ in range(steps):
        hist.append(loss(th))
        g = grad(th)
        v = 0.9 * v + 0.1 * g * g
        th = th - eta * g / (np.sqrt(v) + 1e-8)
    curves['RMSProp'] = smooth(np.array(hist))

    # Adam
    th = theta0.copy()
    m = np.zeros(d)
    v = np.zeros(d)
    hist = []
    for t in range(1, steps + 1):
        hist.append(loss(th))
        g = grad(th)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        th = th - eta * m_hat / (np.sqrt(v_hat) + 1e-8)
    curves['Adam'] = smooth(np.array(hist))

    print("\n[3] 病态二次型 + 梯度噪声：末段 50 步平均损失：")
    for name, c in curves.items():
        print(f"    {name}: {c[-50:].mean():.3e}")
    return curves, A


# ============================================================
# 4. 预条件后的条件数
# ============================================================
def verify_conditioning(A):
    # 对 θ~N(0,I) 有 E[g g^T] = A A^T，直接取这个二阶矩作为 Σ
    Sig = A @ A.T
    w = np.linalg.eigvalsh(Sig)
    cond_none = w.max() / w.min()

    U = np.linalg.eigh(Sig)[1]
    InvSqrt = U @ np.diag(1 / np.sqrt(w)) @ U.T
    cond_full = np.linalg.cond(InvSqrt @ Sig @ InvSqrt)

    d = np.diag(Sig)
    Dinv = np.diag(1 / np.sqrt(d))
    cond_diag = np.linalg.cond(Dinv @ Sig @ Dinv)

    print(f"\n[4] 预条件后梯度二阶矩的条件数：")
    print(f"    无预条件 {cond_none:.2f}，对角(AdaGrad) {cond_diag:.2f}，"
          f"全矩阵 {cond_full:.2f}")
    return cond_none, cond_diag, cond_full


def make_figure(cs, Js, J_star, J_diag, J_eye, curves, conds, ident_err):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (A) J(c) 在 c=1 取最小
    ax = axes[0, 0]
    ax.loglog(cs, Js, lw=2, color='#2b6cb0')
    ax.axvline(1.0, color='r', ls='--', lw=1.5,
               label=f'c=1, J*={Js.min():.1f}')
    ax.set_xlabel('缩放系数 $c$（$H=c\\Sigma^{1/2}$）')
    ax.set_ylabel('上界 $\\mathrm{tr}(H)+\\mathrm{tr}(\\Sigma H^{-1})$')
    ax.set_title('(A) 最优预条件子恰为 $H^*=\\Sigma^{1/2}$', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    # (B) 三种 H 的上界比较
    ax = axes[0, 1]
    names = ['单位阵\n(SGD)', '对角近似\n(AdaGrad)', '全矩阵\n$\\Sigma^{1/2}$']
    vals = [J_eye, J_diag, J_star]
    bars = ax.bar(names, vals, color=['#a0aec0', '#ed8936', '#2b6cb0'])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f'{v:.1f}',
                ha='center', va='bottom', fontsize=10)
    ax.set_ylabel('收敛上界')
    ax.set_title('(B) 对角近似付出多少上界代价', fontsize=11)
    ax.grid(alpha=0.3, axis='y')

    # (C) 优化曲线
    ax = axes[1, 0]
    for name, c in curves.items():
        ax.semilogy(c, lw=2, label=name)
    ax.set_xlabel('迭代步数')
    ax.set_ylabel('损失 $L(\\theta_t)$')
    ax.set_title('(C) 病态二次型 + 噪声上的优化器对比', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    # (D) 预条件后的条件数
    ax = axes[1, 1]
    labels = ['无预条件', '对角 (AdaGrad)', '全矩阵']
    vals = list(conds)
    bars = ax.bar(labels, vals, color=['#a0aec0', '#ed8936', '#2b6cb0'])
    ax.set_yscale('log')
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f'{v:.1f}',
                ha='center', va='bottom', fontsize=10)
    ax.set_ylabel('条件数（对数）')
    ax.set_title('(D) 白化效果：全矩阵把条件数压到 1', fontsize=11)
    ax.grid(alpha=0.3, axis='y', which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_adagrad_derivation.png', dpi=150,
                bbox_inches='tight')
    print("\n图已保存：fig_05_06_adagrad_derivation.png")


if __name__ == '__main__':
    err = verify_identity()
    cs, Js, J_star, J_diag, J_eye = verify_optimal_H()
    curves, A = run_optimizers()
    conds = verify_conditioning(A)
    make_figure(cs, Js, J_star, J_diag, J_eye, curves, conds, err)
