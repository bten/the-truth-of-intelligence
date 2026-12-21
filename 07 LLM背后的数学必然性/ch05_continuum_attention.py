"""
连续化 Softmax Attention 的数学推导与实验验证

核心内容：
1. 标准 Softmax Attention 是计数测度上的 Gibbs 分布
2. 连续化 Attention 将求和替换为积分，得到基于基测度的密度
3. 通过线性插值 k(s), v(s)，积分可闭式求解，引入 φ₁(x) 和 φ₂(x)
4. 最终结果等价于在标准 attention 的 logits 上加一个修正项 b_{t,i}
5. b_{t,i} 的泰勒展开表明它本质上是二阶差分（Short Conv）

参考：苏剑林《连续化 Softmax Attention》https://spaces.ac.cn/archives/11980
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
# 1. 核心函数 φ₁(x) 和 φ₂(x)
# ============================================================

def phi1(x):
    """φ₁(x) = ∫₀¹ e^{sx} ds = (e^x - 1) / x，x=0 时取极限为 1"""
    x = np.asarray(x, dtype=float)
    result = np.empty_like(x)
    small = np.abs(x) < 1e-8
    # 对于 x ≈ 0，使用泰勒展开 φ₁(x) = 1 + x/2 + x²/6 + ...
    result[small] = 1.0 + x[small] / 2.0 + x[small] ** 2 / 6.0
    result[~small] = (np.exp(x[~small]) - 1.0) / x[~small]
    return result


def phi2(x):
    """φ₂(x) = ∫₀¹ e^{sx}(1-s) ds = (e^x - 1 - x) / x²，x=0 时取极限为 1/2"""
    x = np.asarray(x, dtype=float)
    result = np.empty_like(x)
    small = np.abs(x) < 1e-8
    # 对于 x ≈ 0，使用泰勒展开 φ₂(x) = 1/2 + x/6 + x²/24 + ...
    result[small] = 0.5 + x[small] / 6.0 + x[small] ** 2 / 24.0
    result[~small] = (np.exp(x[~small]) - 1.0 - x[~small]) / (x[~small] ** 2)
    return result


def verify_phi_identity():
    """验证恒等式：φ₁(x) - φ₂(x) = e^x · φ₂(-x)"""
    x = np.linspace(-3, 3, 1000)
    lhs = phi1(x) - phi2(x)
    rhs = np.exp(x) * phi2(-x)
    max_err = np.max(np.abs(lhs - rhs))
    print(f"[验证] φ₁(x) - φ₂(x) = e^x·φ₂(-x)，最大误差: {max_err:.2e}")
    assert max_err < 1e-8, "恒等式验证失败！"
    print("[验证] 通过 ✓")
    return max_err


# ============================================================
# 2. 标准 Softmax Attention（离散）
# ============================================================

def softmax(x, axis=-1):
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def standard_attention(q, K, V):
    """
    标准 softmax attention：o = Σ_i exp(q·k_i) v_i / Σ_i exp(q·k_i)
    q: (d,), K: (n, d), V: (n, d_v)
    """
    scores = K @ q  # (n,)
    weights = softmax(scores)
    return weights @ V, weights


# ============================================================
# 3. 连续化 Attention 的两种实现：数值积分（真值）与闭式解
# ============================================================

def continuum_attention_numerical(q, K, V, k0=None, v0=None, n_samples=10000):
    """
    连续化 attention 的数值积分实现（作为 ground truth）
    o_t = ∫₀ᵗ exp(q·k(s)) v(s) ds / ∫₀ᵗ exp(q·k(s)) ds
    其中 k(s), v(s) 在整数点间线性插值
    """
    n = K.shape[0]
    d = K.shape[1]

    if k0 is None:
        k0 = np.zeros(d)
    if v0 is None:
        v0 = np.zeros(V.shape[1])

    # 构造包含 k0 的完整序列
    K_full = np.vstack([k0[None, :], K])  # (n+1, d)
    V_full = np.vstack([v0[None, :], V])  # (n+1, d_v)

    # 在 [0, n] 上均匀采样
    s = np.linspace(0, n, n_samples)
    # 对每个 s，找到所在区间 [i, i+1]
    idx = np.clip(np.floor(s).astype(int), 0, n - 1)
    frac = s - idx

    # 线性插值
    k_s = K_full[idx] * (1 - frac[:, None]) + K_full[idx + 1] * frac[:, None]
    v_s = V_full[idx] * (1 - frac[:, None]) + V_full[idx + 1] * frac[:, None]

    # 计算 q·k(s)
    qk = k_s @ q  # (n_samples,)

    # 积分（梯形法）
    integrand_num = np.exp(qk)[:, None] * v_s
    integrand_den = np.exp(qk)

    ds = s[1] - s[0]
    num = np.trapezoid(integrand_num, s, axis=0)
    den = np.trapezoid(integrand_den, s)

    return num / den, qk


def continuum_attention_closed_form(q, K, V, k0=None, v0=None):
    """
    连续化 attention 的闭式解
    o_t = Σ_{i=0}^t exp(a_{t,i} + b_{t,i}) v_i / Σ_{i=0}^t exp(a_{t,i} + b_{t,i})

    其中 a_{t,i} = q·k_i，b_{t,i} 由 φ₂ 函数给出：
      i=0:     exp(b) = φ₂(a_1 - a_0)
      1≤i≤t-1: exp(b) = φ₂(a_{i-1} - a_i) + φ₂(a_{i+1} - a_i)
      i=t:     exp(b) = φ₂(a_{t-1} - a_t)
    """
    n = K.shape[0]
    d = K.shape[1]

    if k0 is None:
        k0 = np.zeros(d)
    if v0 is None:
        v0 = np.zeros(V.shape[1])

    K_full = np.vstack([k0[None, :], K])  # (n+1, d)
    V_full = np.vstack([v0[None, :], V])  # (n+1, d_v)

    # a_i = q · k_i
    a = K_full @ q  # (n+1,)

    # 计算 b_i
    log_b = np.zeros(n + 1)
    # i = 0
    log_b[0] = np.log(phi2(a[1] - a[0]) + 1e-300)
    # i = n
    log_b[n] = np.log(phi2(a[n - 1] - a[n]) + 1e-300)
    # 1 ≤ i ≤ n-1
    for i in range(1, n):
        log_b[i] = np.log(phi2(a[i - 1] - a[i]) + phi2(a[i + 1] - a[i]) + 1e-300)

    # 修正后的 logits
    logits = a + log_b
    weights = softmax(logits)
    output = weights @ V_full

    return output, weights, a, log_b


# ============================================================
# 4. 验证：闭式解与数值积分的一致性
# ============================================================

def verify_closed_form_vs_numerical():
    print("\n" + "=" * 60)
    print("验证：闭式解 vs 数值积分")
    print("=" * 60)

    np.random.seed(42)
    n, d, d_v = 8, 16, 16
    q = np.random.randn(d) * 0.5
    K = np.random.randn(n, d) * 0.5
    V = np.random.randn(n, d_v) * 0.5
    k0 = np.zeros(d)
    v0 = np.zeros(d_v)

    out_num, _ = continuum_attention_numerical(q, K, V, k0, v0, n_samples=50000)
    out_closed, weights, a, log_b = continuum_attention_closed_form(q, K, V, k0, v0)

    err = np.max(np.abs(out_num - out_closed))
    print(f"输出向量最大绝对误差: {err:.2e}")
    assert err < 1e-3, f"闭式解与数值积分不一致！误差 {err}"
    print("[验证] 闭式解与数值积分一致 ✓")

    # 检查 b_{t,i} 的二阶差分近似
    # b_i ≈ (a_{i-1} + a_{i+1} - 2*a_i) / 6
    print("\nb_{t,i} 及其二阶差分近似：")
    print(f"{'i':>3} {'a_i':>10} {'b_i (exact)':>14} {'b_i (2nd diff approx)':>22} {'diff':>10}")
    for i in range(n + 1):
        if i == 0 or i == n:
            approx = float('nan')
        else:
            approx = (a[i - 1] + a[i + 1] - 2 * a[i]) / 6.0
        exact = log_b[i]
        print(f"{i:>3} {a[i]:>10.4f} {exact:>14.6f} {approx:>22.6f} {abs(exact - approx):>10.2e}")

    return err


# ============================================================
# 5. 可视化：φ 函数、二阶差分近似、标准 vs 连续 attention
# ============================================================

def plot_phi_functions():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    x = np.linspace(-5, 5, 500)

    # 左图：φ₁ 和 φ₂
    axes[0].plot(x, phi1(x), 'b-', linewidth=2, label=r'$\varphi_1(x) = \frac{e^x - 1}{x}$')
    axes[0].plot(x, phi2(x), 'r--', linewidth=2, label=r'$\varphi_2(x) = \frac{e^x - 1 - x}{x^2}$')
    axes[0].axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    axes[0].axvline(x=0, color='gray', linestyle=':', alpha=0.5)
    axes[0].set_xlabel('x', fontsize=12)
    axes[0].set_ylabel('函数值', fontsize=12)
    axes[0].set_title(r'$\varphi_1(x)$ 与 $\varphi_2(x)$', fontsize=14)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(-0.5, 3)

    # 右图：恒等式验证
    lhs = phi1(x) - phi2(x)
    rhs = np.exp(x) * phi2(-x)
    axes[1].plot(x, lhs, 'b-', linewidth=2, label=r'$\varphi_1(x) - \varphi_2(x)$')
    axes[1].plot(x, rhs, 'r--', linewidth=2, label=r'$e^x \cdot \varphi_2(-x)$')
    axes[1].plot(x, lhs - rhs, 'g:', linewidth=3, label='差值（理论为 0）')
    axes[1].axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    axes[1].set_xlabel('x', fontsize=12)
    axes[1].set_ylabel('函数值', fontsize=12)
    axes[1].set_title(r'恒等式验证：$\varphi_1 - \varphi_2 = e^x \varphi_2(-x)$', fontsize=13)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_07_05_continuum_phi.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n[图] 已保存 fig_07_05_continuum_phi.png")


def plot_second_difference_approximation():
    """验证 b_{t,i} ≈ 二阶差分 / 6"""
    np.random.seed(123)
    n, d = 20, 32
    q = np.random.randn(d) * 0.3
    K = np.random.randn(n, d) * 0.3
    k0 = np.zeros(d)

    K_full = np.vstack([k0[None, :], K])
    a = K_full @ q  # (n+1,)

    # 计算精确的 b_i
    log_b = np.zeros(n + 1)
    log_b[0] = np.log(phi2(a[1] - a[0]) + 1e-300)
    log_b[n] = np.log(phi2(a[n - 1] - a[n]) + 1e-300)
    for i in range(1, n):
        log_b[i] = np.log(phi2(a[i - 1] - a[i]) + phi2(a[i + 1] - a[i]) + 1e-300)

    # 二阶差分近似（仅内部点）
    b_approx = np.full(n + 1, np.nan)
    for i in range(1, n):
        b_approx[i] = (a[i - 1] + a[i + 1] - 2 * a[i]) / 6.0

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    idx = np.arange(n + 1)
    mask = ~np.isnan(b_approx)

    axes[0].plot(idx, log_b, 'bo-', linewidth=2, markersize=6, label=r'精确 $b_{t,i}$')
    axes[0].plot(idx[mask], b_approx[mask], 'rs--', linewidth=2, markersize=6,
                 label=r'二阶差分近似 $(a_{i-1}+a_{i+1}-2a_i)/6$')
    axes[0].set_xlabel('位置 i', fontsize=12)
    axes[0].set_ylabel(r'$b_{t,i}$', fontsize=12)
    axes[0].set_title(r'$b_{t,i}$ 的精确值与二阶差分近似', fontsize=14)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # 残差
    residual = log_b[mask] - b_approx[mask]
    axes[1].bar(idx[mask], residual, color='green', alpha=0.7)
    axes[1].axhline(y=0, color='red', linestyle='--', linewidth=1)
    axes[1].set_xlabel('位置 i', fontsize=12)
    axes[1].set_ylabel('残差（精确 - 近似）', fontsize=12)
    axes[1].set_title('二阶差分近似的残差', fontsize=14)
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('fig_07_05_continuum_second_diff.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[图] 已保存 fig_07_05_continuum_second_diff.png")


def plot_standard_vs_continuum():
    """比较标准 attention 与连续化 attention 的权重分布"""
    np.random.seed(777)
    n, d, d_v = 12, 64, 64
    q = np.random.randn(d) * 0.3
    K = np.random.randn(n, d) * 0.3
    V = np.random.randn(n, d_v) * 0.3

    # 标准 attention
    _, w_std = standard_attention(q, K, V)

    # 连续化 attention（闭式解）
    _, w_cont, a, log_b = continuum_attention_closed_form(q, K, V)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 权重对比
    x = np.arange(n)
    width = 0.35
    axes[0].bar(x - width / 2, w_std, width, label='标准 Attention', color='steelblue', alpha=0.8)
    axes[0].bar(x + width / 2, w_cont[1:], width, label='连续化 Attention', color='coral', alpha=0.8)
    axes[0].set_xlabel('Key 位置 i', fontsize=12)
    axes[0].set_ylabel('注意力权重', fontsize=12)
    axes[0].set_title('标准 vs 连续化 Attention 权重对比', fontsize=14)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3, axis='y')

    # 修正项 b_{t,i} 对 logits 的影响
    axes[1].plot(x, a[1:], 'bo-', linewidth=2, label=r'原始 $a_{t,i} = q \cdot k_i$')
    axes[1].plot(x, a[1:] + log_b[1:], 'rs--', linewidth=2, label=r'修正后 $a_{t,i} + b_{t,i}$')
    axes[1].set_xlabel('Key 位置 i', fontsize=12)
    axes[1].set_ylabel('logit 值', fontsize=12)
    axes[1].set_title(r'修正项 $b_{t,i}$ 对 logits 的平滑作用', fontsize=14)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_07_05_continuum_vs_standard.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[图] 已保存 fig_07_05_continuum_vs_standard.png")

    # 定量分析
    print("\n标准 vs 连续化 Attention 权重对比：")
    print(f"  标准 Attention 权重熵: {-np.sum(w_std * np.log(w_std + 1e-15)):.4f}")
    print(f"  连续化 Attention 权重熵: {-np.sum(w_cont[1:] * np.log(w_cont[1:] + 1e-15)):.4f}")
    print(f"  权重分布 L1 距离: {np.sum(np.abs(w_std - w_cont[1:])):.4f}")


# ============================================================
# 主函数
# ============================================================

def main():
    print("=" * 60)
    print("连续化 Softmax Attention：推导验证与可视化")
    print("=" * 60)

    # 验证恒等式
    verify_phi_identity()

    # 验证闭式解
    verify_closed_form_vs_numerical()

    # 生成可视化
    plot_phi_functions()
    plot_second_difference_approximation()
    plot_standard_vs_continuum()

    print("\n" + "=" * 60)
    print("全部验证通过！")
    print("=" * 60)


if __name__ == '__main__':
    main()
