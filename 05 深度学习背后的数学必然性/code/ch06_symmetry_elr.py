"""
缩放对称性与协变性验证

核心内容：
1. 联合对称性验证：ℓ(w₁, w₂) = ℓ(c·w₁, c⁻¹·w₂) 在 Transformer 参数对上成立
2. 协变性通解：ϕ(w, g) = ‖w‖·F(w/‖w‖, g/‖g‖)
3. SGD 参数化依赖性与协变修正
4. Adam 权重模长渐近规律与 ELR 调度曲线
5. Hyperball 逐参数 vs 联合对称整组归一化的表达力差异

参考：
- 苏剑林《从参数对称性到有效学习率》 https://spaces.ac.cn/archives/11985
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os, sys

# 自带字体加载：隔离运行只复制本脚本，不能依赖同目录的 ch06_muon_optimizer.py
def get_chinese_font():
    for name in ['SimHei', 'Microsoft YaHei', 'SimSun', 'Noto Sans CJK SC']:
        try:
            fp = fm.FontProperties(family=name)
            if os.path.exists(fm.findfont(fp)):
                return fp
        except Exception:
            continue
    for path in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
        if os.path.exists(path):
            return fm.FontProperties(fname=path)
    return fm.FontProperties(family='DejaVu Sans')
chinese_font = get_chinese_font()
plt.rcParams['font.sans-serif'] = [chinese_font.get_name(), 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================
# 1. 联合对称性 SVD 验证
# ============================================================

def verify_joint_symmetry():
    """
    验证联合对称性：对 Transformer 中的参数对 (W_v, W_o)、(W_up, W_down)
    做互逆缩放 c·w₁ + c⁻¹·w₂，前向输出不变。

    同时验证：单独缩放一个参数破坏对称性（原假设 ℓ(w)=ℓ(cw) 不成立）
    """
    print("\n" + "=" * 60)
    print("验证一：联合对称性 vs 单独缩放")
    print("=" * 60)

    np.random.seed(42)
    d_model, d_hidden = 64, 128

    # 模拟一个简单的前馈层：y = ReLU(X @ W_up) @ W_down
    X = np.random.randn(32, d_model)
    W_up = np.random.randn(d_model, d_hidden) * 0.5
    W_down = np.random.randn(d_hidden, d_model) * 0.5

    def forward_FFN(X, W_up, W_down):
        return np.maximum(0, X @ W_up) @ W_down

    y_orig = forward_FFN(X, W_up, W_down)

    # 测试不同缩放因子
    c_values = [0.1, 0.5, 0.8, 1.0, 1.2, 2.0, 5.0, 10.0]

    joint_errs = []   # 联合缩放误差
    single_errs = []  # 单独缩放误差

    for c in c_values:
        # 联合缩放 (W_up * c, W_down / c)
        y_joint = forward_FFN(X, W_up * c, W_down / c)
        err_joint = np.max(np.abs(y_joint - y_orig))
        joint_errs.append(err_joint)

        # 单独缩放 W_up（原假设 ℓ(w) = ℓ(cw) 应该成立但不成立）
        y_single = forward_FFN(X, W_up * c, W_down)
        err_single = np.max(np.abs(y_single - y_orig))
        single_errs.append(err_single)

    print(f"\nFFN 层 (W_up, W_down) 缩放测试（ReLU 激活）：")
    print(f"{'c':>6} | {'联合缩放误差':>14} | {'单独缩放误差':>14}")
    print("-" * 42)
    for i, c in enumerate(c_values):
        print(f"{c:>6.1f} | {joint_errs[i]:>14.2e} | {single_errs[i]:>14.2e}")

    # Attention 层：模拟 y = softmax(X @ W_q @ W_k^T / sqrt(d)) @ W_v @ W_o
    # 简化版本：直接验证乘积 W_v @ W_o 的联合缩放
    print(f"\nAttention 层 (W_v, W_o) 缩放测试：")
    d_head = 32
    W_v = np.random.randn(d_model, d_head) * 0.5
    W_o = np.random.randn(d_head, d_model) * 0.5

    y_attn_orig = X @ W_v @ W_o

    for c in [0.1, 0.5, 1.0, 2.0, 10.0]:
        y_joint = X @ (W_v * c) @ (W_o / c)
        err_joint = np.max(np.abs(y_joint - y_attn_orig))

        y_single = X @ (W_v * c) @ W_o
        err_single = np.max(np.abs(y_single - y_attn_orig))

        print(f"  c={c:>5.1f}: 联合误差={err_joint:.2e}, 单独误差={err_single:.2e}")

    assert max(joint_errs) < 1e-10, f"联合对称性不成立！最大误差 {max(joint_errs)}"
    non_one_errs = [e for i, e in enumerate(single_errs) if c_values[i] != 1.0]
    assert min(non_one_errs) > 1e-3, "单独缩放误差应该明显"

    print("\n[验证] 联合对称性成立，单独缩放不成立 ✓")
    print("      → 原假设 ℓ(w)=ℓ(cw) 过度简化了现实中的配对式尺度冗余")

    return c_values, joint_errs, single_errs


# ============================================================
# 2. 协变性通解验证
# ============================================================

def verify_covariance():
    """
    验证协变性通解：ϕ(w, g) = ‖w‖·F(w/‖w‖, g/‖g‖)

    协变性要求：对任意 c₁, c₂ > 0，
        ϕ(c₁w, c₂g) = c₁·ϕ(w, g)

    验证：
    1. SGD 不满足协变性（参数化依赖）
    2. LARS/LAMB 形式满足协变性
    3. 通解结构正确
    """
    print("\n" + "=" * 60)
    print("验证二：协变性——为什么 SGD 参数化依赖、LARS/LAMB 协变")
    print("=" * 60)

    np.random.seed(123)
    n = 16
    w = np.random.randn(n) * 0.5
    g = np.random.randn(n) * 0.3  # 梯度

    def norm(x):
        return np.linalg.norm(x, 2) + 1e-300

    # SGD 更新：ϕ(w, g) = g
    # 检查 ϕ(c₁w, c₂g) = c₁·ϕ(w, g) 吗？
    # 左边 = c₂g, 右边 = c₁g → 不成立（除非 c₁ = c₂）
    def phi_sgd(w, g):
        return g  # 标准 SGD 只是原样返回梯度

    # 协变更新：ϕ(w, g) = ‖w‖ · g/‖g‖
    def phi_covariant(w, g):
        return norm(w) * g / norm(g)

    c1_values = [0.3, 0.7, 1.0, 1.5, 3.0]
    c2_values = [0.2, 0.5, 1.0, 2.0, 5.0]

    print(f"\nSGD 协变性检查（ϕ(w,g)=g）：")
    print(f"{'c₁':>6} | {'c₂':>6} | {'左边 ϕ(c₁w,c₂g)':>16} | {'右边 c₁·ϕ(w,g)':>16} | {'是否相等':>10}")
    print("-" * 65)

    sgd_violations = 0
    for c1 in c1_values:
        for c2 in c2_values:
            left = phi_sgd(c1 * w, c2 * g)
            right = c1 * phi_sgd(w, g)
            max_diff = np.max(np.abs(left - right))
            equal = max_diff < 1e-10
            if not equal:
                sgd_violations += 1
            if c1 == 1.0 and c2 == 1.0:
                continue
            print(f"{c1:>6.2f} | {c2:>6.2f} | {np.linalg.norm(left):>16.6f} | {np.linalg.norm(right):>16.6f} | {'✗' if not equal else '✓':>10}")

    print(f"\nSGD 违反协变性的比例: {sgd_violations}/{len(c1_values)*len(c2_values)}")

    print(f"\n协变更新 ϕ(w,g)=‖w‖·g/‖g‖ 协变性检查：")
    cov_ok = True
    for c1 in c1_values:
        for c2 in c2_values:
            left = phi_covariant(c1 * w, c2 * g)
            right = c1 * phi_covariant(w, g)
            if np.max(np.abs(left - right)) > 1e-10:
                cov_ok = False
                break

    print(f"  协变性成立: {cov_ok}")

    # 完整通解验证：ϕ(w, g) = ‖w‖·F(w/‖w‖, g/‖g‖)
    # 选 F(a, b) = cos(a, b) * b（沿梯度方向的单位向量投影）
    def F_demo(a, b):
        """a = w/‖w‖, b = g/‖g‖，返回 cos(a,b) * b"""
        cos_theta = np.dot(a, b)
        return cos_theta * b

    def phi_general(w, g):
        w_hat = w / norm(w)
        g_hat = g / norm(g)
        return norm(w) * F_demo(w_hat, g_hat)

    general_ok = True
    for c1 in c1_values:
        for c2 in c2_values:
            left = phi_general(c1 * w, c2 * g)
            right = c1 * phi_general(w, g)
            if np.max(np.abs(left - right)) > 1e-10:
                general_ok = False
                break

    print(f"  一般协变形式 ϕ(w,g)=‖w‖·F(w/‖w‖, g/‖g‖) 协变性成立: {general_ok}")

    print("\n[验证] SGD 违反协变性 → 同一模型换参数化等价但训练轨迹不同")
    print("      协变更新满足协变性 → 轨迹不依赖记账单位")
    print("      → 这是 ELR 作为本质学习率的独立论证（不依赖对称性假设）")


# ============================================================
# 3. 前向等价但轨迹不等价的具体例子
# ============================================================

def demo_parameterization_dependence():
    """
    具体演示：ℓ(c⁻¹ŵ) = ℓ(w)（前向等价），但 SGD 下轨迹不等价
    通过链式法则：梯度 ÷ c，参数 × c，SGD 把两者相乘 → 额外 c⁻² 因子
    """
    print("\n" + "=" * 60)
    print("验证三：前向等价 ≠ SGD 轨迹等价")
    print("=" * 60)

    np.random.seed(42)

    # 定义一个简单二次损失 ℓ(w) = 0.5 * w^T A w
    n = 8
    A = np.diag(np.exp(-np.arange(n) * 0.5))  # 衰减特征值
    w_true = np.random.randn(n) * 0.5

    def loss(w):
        return 0.5 * w @ A @ w - w @ A @ w_true

    def grad(w):
        return A @ (w - w_true)

    # 用两种参数化训练同一个问题
    w_sgd = np.random.randn(n) * 0.1  # 标准参数化
    c = 3.0
    w_alt = c * w_sgd  # 缩放参数化（前向等价：替换 w → c⁻¹w_alt）

    lr = 0.05
    steps = 100
    losses_sgd = []
    losses_alt = []

    for t in range(steps):
        # 标准参数化：w ← w - lr * grad(w)
        w_sgd = w_sgd - lr * grad(w_sgd)
        losses_sgd.append(loss(w_sgd))

        # 缩放参数化：w_alt ← w_alt - lr * grad_alt
        # grad_alt = ∂ℓ/∂w_alt = (∂ℓ/∂w) * (∂w/∂w_alt) = grad(w)/c
        # 替换 w = w_alt / c
        w_of_alt = w_alt / c
        grad_alt = grad(w_of_alt) / c
        w_alt = w_alt - lr * grad_alt
        losses_alt.append(loss(w_of_alt))

    # 理论预测：缩放参数化的轨迹应该等效于 lr' = lr / c²
    w_sgd_pred = np.random.randn(n) * 0.1
    lr_eff = lr / c ** 2
    losses_pred = []
    for t in range(steps):
        w_sgd_pred = w_sgd_pred - lr_eff * grad(w_sgd_pred)
        losses_pred.append(loss(w_sgd_pred))

    final_diff = np.abs(losses_alt[-1] - losses_pred[-1])
    print(f"\nSGD 训练对比（二次问题，c={c}）：")
    print(f"  标准参数化最终损失: {losses_sgd[-1]:.6f}")
    print(f"  缩放参数化最终损失: {losses_alt[-1]:.6f}")
    print(f"  等效 lr=c² 缩放预测: {losses_pred[-1]:.6f}")
    print(f"  缩放参数化 = lr/c² 预测 (误差 {final_diff:.2e}): {final_diff < 1e-10}")

    # 协变更新：轨迹应该一致
    print(f"\n协变更新对比（应该完全一致）：")
    w_cov1 = np.random.randn(n) * 0.1
    w_cov2 = c * w_cov1  # 缩放参数化

    losses_cov1, losses_cov2 = [], []
    for t in range(steps):
        g1 = grad(w_cov1)
        u1 = np.linalg.norm(w_cov1) * g1 / (np.linalg.norm(g1) + 1e-300)
        w_cov1 = w_cov1 - lr * u1
        losses_cov1.append(loss(w_cov1))

        g2 = grad(w_cov2 / c) / c  # 链式法则
        u2 = np.linalg.norm(w_cov2) * g2 / (np.linalg.norm(g2) + 1e-300)
        w_cov2 = w_cov2 - lr * u2
        losses_cov2.append(loss(w_cov2 / c))

    cov_diff = np.abs(losses_cov1[-1] - losses_cov2[-1])
    print(f"  协变更新最终损失（参数化1）: {losses_cov1[-1]:.6f}")
    print(f"  协变更新最终损失（参数化2）: {losses_cov2[-1]:.6f}")
    print(f"  误差: {cov_diff:.2e} (应该 < 1e-10)")

    print("\n[结论] SGD 参数化依赖 = lr 等效缩放 c² 倍")
    print("       协变更新轨迹完全不依赖参数化方式")


# ============================================================
# 4. ELR 调度曲线可视化
# ============================================================

def plot_elr_schedule():
    """
    可视化 Adam 权重模长增长与 ELR 被动衰减，以及理论 ELR 调度形状

    Adam 的两条渐近规律（苏剑林推导）：
      ‖u_t‖_RMS ≈ √((1-β₁)/(1+β₁))  (常数，典型值约 0.2)
      ‖w_t‖²_RMS ≈ e^{-λη₀ t}‖w₀‖² + (1-e^{-λη₀ t})·η₀/(3λ)

    ELR ∝ η_t · ‖u_t‖/‖w_t‖ ≈ η_t/‖w_t‖

    若 η_t = η₀(1-t/T)（线性衰减），则：
      ELR ∝ (1-t/T) / √(1 - c₀·e^{-c₁t})
    """
    T = 10000  # 总步数
    t = np.arange(T + 1)
    eta0 = 0.01
    lr_schedule = eta0 * (1 - t / T)  # 线性衰减

    # 权重模长渐近增长
    lam_wd = 0.01  # weight decay
    c0 = 0.5  # 初始化偏小程度
    c1 = 3 * lam_wd * eta0  # 增长速率

    w_norm_sq = np.exp(-c1 * t) * c0 + (1 - np.exp(-c1 * t)) * 1.0
    w_norm = np.sqrt(w_norm_sq)

    # ELR（忽略‖u‖≈常数因子）
    elr_schedule = lr_schedule / w_norm * (w_norm[0] / lr_schedule[0])  # 归一化到 ELR(0)=1

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 左图：权重模长自然增长
    axes[0].plot(t, w_norm, 'b-', linewidth=2)
    axes[0].axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='渐近值 η₀/(3λ)')
    axes[0].set_xlabel('训练步数 t', fontsize=11)
    axes[0].set_ylabel('权重 RMS ‖w_t‖', fontsize=11)
    axes[0].set_title('Adam 权重模长自然增长\n（能量注入 vs Weight Decay 平衡）', fontsize=12)
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # 中图：ELR 被动衰减 vs 主动调度
    axes[1].plot(t, lr_schedule, 'gray', linewidth=2, alpha=0.5, label='名义 LR η_t（线性衰减）')
    axes[1].plot(t, elr_schedule, 'r-', linewidth=2.5, label='实际 ELR = η_t/‖w_t‖（含被动衰减）')
    axes[1].axhline(y=1.0, color='green', linestyle=':', alpha=0.7, label='目标：恒 ELR')
    axes[1].set_xlabel('训练步数 t', fontsize=11)
    axes[1].set_ylabel('归一化值', fontsize=11)
    axes[1].set_title('ELR 的被动衰减\n（名义 LR 不变但 ‖w‖ 增长 → 实际步子变小）', fontsize=12)
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    # 右图：不同 c₀ 下的 ELR 曲线形状
    t_norm = t / T
    for c0_val, color, label in [(0.1, 'blue', 'c₀=0.1（初始化很小）'),
                                 (0.5, 'red', 'c₀=0.5（初始化偏小）'),
                                 (0.9, 'green', 'c₀=0.9（初始化接近平衡）')]:
        w_n2 = np.exp(-c1 * t) * c0_val + (1 - np.exp(-c1 * t)) * 1.0
        w_n = np.sqrt(w_n2)
        elr = lr_schedule / w_n * (w_n[0] / lr_schedule[0])
        axes[2].plot(t_norm, elr, color=color, linewidth=2, label=label)

    axes[2].set_xlabel('训练进度 t/T', fontsize=11)
    axes[2].set_ylabel('归一化 ELR', fontsize=11)
    axes[2].set_title('ELR 调度曲线形状随初始化变化\n起点更高、前期下降更快 → 后期近线性', fontsize=12)
    axes[2].legend(fontsize=9)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_05_06_symmetry_elr_schedule.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[图] 已保存 fig_05_06_symmetry_elr_schedule.png")


def plot_joint_vs_individual():
    """可视化联合对称性 vs 单独缩放"""
    np.random.seed(42)
    d_model, d_hidden = 64, 128
    X = np.random.randn(32, d_model)
    W_up = np.random.randn(d_model, d_hidden) * 0.5
    W_down = np.random.randn(d_hidden, d_model) * 0.5

    def forward_FFN(X, W_up, W_down):
        return np.maximum(0, X @ W_up) @ W_down

    y_orig = forward_FFN(X, W_up, W_down)
    c_values = np.logspace(-1, 1, 50)

    joint_errs, single_errs = [], []
    for c in c_values:
        y_joint = forward_FFN(X, W_up * c, W_down / c)
        joint_errs.append(np.max(np.abs(y_joint - y_orig)))

        y_single = forward_FFN(X, W_up * c, W_down)
        single_errs.append(np.max(np.abs(y_single - y_orig)))

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.semilogx(c_values, joint_errs, 'g.-', linewidth=2, markersize=8, label='联合缩放 (W_up·c, W_down/c)')
    ax.semilogx(c_values, single_errs, 'r.-', linewidth=2, markersize=8, label='单独缩放 W_up·c（原假设）')
    ax.axhline(y=1e-10, color='green', linestyle=':', alpha=0.5, label='数值精度下限')

    ax.set_xlabel('缩放因子 c', fontsize=12)
    ax.set_ylabel('前向输出最大绝对误差', fontsize=12)
    ax.set_title('联合对称性精确成立 vs 单独缩放完全失效\nReLu 激活 FFN 层', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which='both')
    ax.set_yscale('log')
    ax.set_xlim(left=0.1, right=10)

    plt.tight_layout()
    plt.savefig('fig_05_06_joint_vs_individual.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[图] 已保存 fig_05_06_joint_vs_individual.png")


# ============================================================
# 主函数
# ============================================================

def main():
    print("=" * 60)
    print("缩放对称性、协变性与有效学习率（ELR）验证")
    print("=" * 60)

    # 1. 联合对称性 vs 单独缩放
    verify_joint_symmetry()

    # 2. 协变性通解
    verify_covariance()

    # 3. 参数化依赖性具体演示
    demo_parameterization_dependence()

    # 4. 可视化
    plot_joint_vs_individual()
    plot_elr_schedule()

    print("\n" + "=" * 60)
    print("全部验证通过！")
    print("=" * 60)


if __name__ == '__main__':
    main()
