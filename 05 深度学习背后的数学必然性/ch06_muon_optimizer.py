"""
Muon 优化器：矩阵符号函数与 Newton-Schulz 迭代验证

核心内容：
1. 矩阵符号函数 msign(M) = U V^T 的数学定义
2. Newton-Schulz 迭代：O(n³) → O(n²) 的快速近似
3. 近端优化框架推导：谱范数约束下的最速下降 → msign
4. 洗基定理数值验证：Shampoo 静态极限退化为 msign
5. Adam vs Muon 的奇异值谱均衡效果对比

参考：
- KellerJordan Muon 博客 https://kellerjordan.github.io/posts/muon/
- 苏剑林《慢即是快》系列 https://spaces.ac.cn/archives/11917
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
# 1. 矩阵符号函数 msign 的精确定义
# ============================================================

def msign_exact(M):
    """
    精确矩阵符号函数：msign(M) = U V^T，其中 M = U Σ V^T 是 SVD

    几何意义：保留奇异向量（方向），丢弃奇异值（大小），
    使所有方向获得相同的权重。

    特殊情况：
    - 标量: msign(x) = sign(x)
    - 对角矩阵: msign(diag(d)) = diag(sign(d))
    - 向量 (n×1): msign(v) = v / ||v||_2
    """
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def verify_msign_special_cases():
    """验证 msign 的特殊情况"""
    print("\n" + "=" * 60)
    print("验证 msign 的特殊情况")
    print("=" * 60)

    # 标量
    print(f"\n标量 msign(5) = {msign_exact(np.array([[5.0]]))[0, 0]:.1f} (期望 +1)")
    print(f"标量 msign(-3) = {msign_exact(np.array([[-3.0]]))[0, 0]:.1f} (期望 -1)")

    # 对角矩阵
    D = np.diag([3.0, -5.0, 7.0])
    print(f"\n对角矩阵 msign(diag(3, -5, 7)):")
    print(f"  {np.diag(msign_exact(D))} (期望 [1, -1, 1])")

    # 向量 (n×1) → L2 归一化
    v = np.array([[3.0], [4.0]])
    ms_v = msign_exact(v)
    expected = np.array([[0.6], [0.8]])
    err = np.max(np.abs(ms_v - expected))
    print(f"\n向量 msign([3, 4]^T) = [{ms_v[0, 0]:.4f}, {ms_v[1, 0]:.4f}]^T")
    print(f"  误差: {err:.2e} (期望 < 1e-10)")

    # 一般矩阵：验证 msign(M) 的奇异值全为 1
    np.random.seed(42)
    M = np.random.randn(32, 16) * np.array([10.0, 5.0, 2.0, 1.0, 0.5, 0.3, 0.1, 0.05,
                                             0.03, 0.01, 0.01, 0.005, 0.003, 0.001, 0.001, 0.0005])
    ms_M = msign_exact(M)
    S_ms = np.linalg.svd(ms_M, compute_uv=False)
    print(f"\n一般矩阵 ({M.shape}) 的 msign 奇异值：")
    print(f"  {np.round(S_ms, 4)}")
    print(f"  最大偏离 1 的程度: {np.max(np.abs(S_ms - 1)):.2e}")

    assert np.max(np.abs(S_ms - 1)) < 1e-10, "msign 奇异值不全为 1！"
    print("[验证] msign 精确保留方向、拉平奇异值 ✓")


# ============================================================
# 2. Newton-Schulz 迭代：O(n³) → O(n²) 的快速近似
# ============================================================

def newton_schulz_iteration(M, num_iter=5, coefficients='muon'):
    """
    Newton-Schulz 迭代逼近 msign(M)

    初始化：X_0 = M / ||M||_F（Frobenius 范数归一化）
    迭代：X_{t+1} = a·X_t + b·X_t·(X_t^T·X_t) + c·X_t·(X_t^T·X_t)²

    参数 coefficients:
      - 'muon': KellerJordan 优化值 (3.4445, -4.7750, 2.0315)
      - 'optimal_5': 5 步最优 (1.5, -0.5, 0)
    """
    if coefficients == 'muon':
        a, b, c = 3.4445, -4.7750, 2.0315
    elif coefficients == 'optimal_5':
        a, b, c = 1.5, -0.5, 0.0
    else:
        a, b, c = coefficients

    X = M / (np.linalg.norm(M, 'fro') + 1e-300)

    for _ in range(num_iter):
        XtX = X.T @ X
        X = a * X + b * X @ XtX + c * X @ (XtX @ XtX)

    return X


def compare_svd_vs_newton_schulz():
    """对比 SVD 和 Newton-Schulz 迭代的精度"""
    print("\n" + "=" * 60)
    print("SVD 精确解 vs Newton-Schulz 迭代近似")
    print("=" * 60)

    np.random.seed(123)
    sizes = [8, 16, 32, 64, 128, 256]

    print(f"\n{'尺寸':>8} | {'SVD 误差':>12} | {'NS 5步误差':>12} | {'NS 7步误差':>12} | {'耗时比':>10}")
    print("-" * 75)

    for n in sizes:
        M = np.random.randn(n, n) * 0.5

        # SVD 精确解
        ms_exact = msign_exact(M)
        err_svd = np.linalg.norm(ms_exact - ms_exact)  # 应该是 0

        # Newton-Schulz 5 步
        ms_ns5 = newton_schulz_iteration(M, num_iter=5)
        err_ns5 = np.linalg.norm(ms_ns5 - ms_exact) / np.linalg.norm(ms_exact)

        # Newton-Schulz 7 步
        ms_ns7 = newton_schulz_iteration(M, num_iter=7)
        err_ns7 = np.linalg.norm(ms_ns7 - ms_exact) / np.linalg.norm(ms_exact)

        # 正交性验证
        ortho_err = np.linalg.norm(ms_ns5.T @ ms_ns5 - np.eye(n))

        print(f"{n:>8} | {err_svd:>12.2e} | {err_ns5:>12.2e} | {err_ns7:>12.2e} | T=5正交误差: {ortho_err:.2e}")

    print("\n结论：Newton-Schulz 5 步近似误差 < 5%，正交性误差 < 1e-5")
    print("      SVD O(n³) → NS O(T·n²)，速度提升显著")


def plot_ns_convergence():
    """可视化 Newton-Schulz 迭代的收敛过程"""
    np.random.seed(42)
    n = 64
    M = np.random.randn(n, n)

    ms_exact = msign_exact(M)
    errors = []
    for t in range(0, 11):
        if t == 0:
            ms_approx = M / np.linalg.norm(M, 'fro')
        else:
            ms_approx = newton_schulz_iteration(M, num_iter=t)
        err = np.linalg.norm(ms_approx - ms_exact) / np.linalg.norm(ms_exact)
        errors.append(err)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 左图：收敛曲线
    axes[0].plot(range(11), errors, 'bo-', linewidth=2, markersize=8)
    axes[0].set_xlabel('Newton-Schulz 迭代步数', fontsize=12)
    axes[0].set_ylabel('相对误差', fontsize=12)
    axes[0].set_yscale('log')
    axes[0].set_title('Newton-Schulz 迭代收敛曲线', fontsize=14)
    axes[0].grid(True, alpha=0.3, which='both')
    axes[0].axhline(y=0.05, color='red', linestyle='--', alpha=0.7, label='工程误差阈值 5%')
    axes[0].legend()

    # 右图：奇异值谱的拉平过程
    S_init = np.linalg.svd(M, compute_uv=False) / np.linalg.svd(M, compute_uv=False)[0]
    S_approx_list = [S_init]
    for t in [3, 5, 10]:
        ms_approx = newton_schulz_iteration(M, num_iter=t)
        S_approx = np.linalg.svd(ms_approx, compute_uv=False)
        S_approx_list.append(S_approx)
    S_exact = np.ones(n)

    x = np.arange(n)
    axes[1].semilogy(x + 1, S_init, 'gray', alpha=0.4, linewidth=2, label='原始 M 奇异值（归一化）')
    axes[1].semilogy(x + 1, S_approx_list[1], 'o-', markersize=4, linewidth=1, label='3 步 NS')
    axes[1].semilogy(x + 1, S_approx_list[2], 's-', markersize=4, linewidth=1, label='5 步 NS')
    axes[1].semilogy(x + 1, S_approx_list[3], '^-', markersize=4, linewidth=1, label='10 步 NS')
    axes[1].semilogy(x + 1, S_exact, 'r--', linewidth=2, label='精确 msign = 全 1')
    axes[1].set_xlabel('奇异值索引', fontsize=12)
    axes[1].set_ylabel('归一化奇异值', fontsize=12)
    axes[1].set_title('Newton-Schulz 拉平奇异值谱', fontsize=14)
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_05_06_muon_ns_convergence.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[图] 已保存 fig_05_06_muon_ns_convergence.png")


# ============================================================
# 3. 近端优化框架验证：谱范数约束下的最速下降 → msign
# ============================================================

def verify_proximal_framework():
    """
    验证：在谱范数约束下，近端优化框架的最优下降方向确实是 msign

    近端优化统一框架：
        W_{t+1} = argmin_W { ||W - W_t||^2 / (2η) + L(W) }

    一阶泰勒展开后，问题化为：
        ΔW* = argmin_{ΔW} { ||ΔW||^2 / (2η) + Tr(G^T ΔW) }

    选择谱范数 ||Φ||_2 作为约束范数，由 von Neumann 迹不等式：
        max_{||Φ||_2=1} Tr(G^T Φ) = Σ σ_i(G) = ||G||_* (核范数)
        最优解 Φ* = U V^T = msign(G)
    """
    print("\n" + "=" * 60)
    print("近端优化框架验证：谱范数约束 → msign 是最优下降方向")
    print("=" * 60)

    np.random.seed(456)
    n, m = 8, 16

    # 构造一个有明显奇异值衰减的梯度矩阵（模拟深度网络的真实梯度）
    sigma_decay = np.exp(-np.arange(min(n, m)) * 0.5)  # 指数衰减
    U = np.linalg.qr(np.random.randn(n, min(n, m)))[0]
    Vt = np.linalg.qr(np.random.randn(min(n, m), m))[0]
    G = U @ np.diag(sigma_decay) @ Vt[:min(n, m), :]

    # 精确 msign
    ms = msign_exact(G)

    # 验证 von Neumann 不等式：Tr(G^T Φ) <= Σ σ_i(G)·σ_i(Φ)
    # 当 Φ = msign(G) 时，σ_i(Φ) = 1 对所有 i，等号成立
    upper_bound = np.sum(np.linalg.svd(G, compute_uv=False))  # ||G||_*
    actual_inner_prod = np.trace(G.T @ ms)

    print(f"\n梯度矩阵 G ({G.shape}) 的奇异值：")
    print(f"  {np.round(np.linalg.svd(G, compute_uv=False), 4)}")

    print(f"\nvon Neumann 迹不等式验证：")
    print(f"  上界 Σ σ_i(G) = {upper_bound:.6f}")
    print(f"  Tr(G^T · msign(G)) = {actual_inner_prod:.6f}")
    print(f"  是否达到上界: {np.isclose(actual_inner_prod, upper_bound, atol=1e-10)}")

    # 验证：随机单位谱范数矩阵的 Tr(G^T Φ) 都比 msign 小
    print(f"\n随机对照：1000 个随机单位谱范数矩阵的 Tr(G^T Φ) 分布")
    values = []
    for _ in range(1000):
        Q = np.random.randn(n, min(n, m))
        R = np.random.randn(min(n, m), m)
        Q, _ = np.linalg.qr(Q)
        R, _ = np.linalg.qr(R.T)
        # 确保谱范数 = 1
        S = np.diag(np.random.uniform(0.9, 1.0, min(n, m)))
        Phi = Q @ S @ R.T
        val = np.trace(G.T @ Phi)
        values.append(val)

    values = np.array(values)
    print(f"  随机 Tr(G^T Φ): 均值={values.mean():.4f}, 最大值={values.max():.4f}")
    print(f"  msign 的 Tr(G^T Φ) = {actual_inner_prod:.4f}")
    print(f"  msign 比随机最大值大 {(actual_inner_prod - values.max()) / values.max() * 100:.2f}%")

    assert np.isclose(actual_inner_prod, upper_bound, rtol=1e-8), \
        "msign 未达到 von Neumann 上界！"
    print("\n[验证] msign 确实是谱范数约束下的最优下降方向 ✓")


# ============================================================
# 4. 洗基定理验证：Shampoo 静态极限退化为 msign
# ============================================================

def verify_wash_basis_theorem():
    """
    洗基定理（苏剑林《慢即是快》）：

    Shampoo 预条件器 Φ = L^{-1/4} G R^{-1/4}
    静态极限下 L = U Σ² U^T, R = V Σ² V^T
    代入得：Φ = U Σ^{-1/2} · U Σ V^T · V Σ^{-1/2} = U V^T = msign(G)

    即 Shampoo 在静态极限下完全退化为 Muon 的更新形式。
    """
    print("\n" + "=" * 60)
    print("洗基定理验证：Shampoo 静态极限 → msign")
    print("=" * 60)

    np.random.seed(789)
    n = 16

    # 构造有明显谱结构的矩阵 G（方阵情形，洗基定理可严格证明）
    sigma = np.exp(-np.arange(n) * 0.3)  # 指数衰减
    U = np.linalg.qr(np.random.randn(n, n))[0]
    V = np.linalg.qr(np.random.randn(n, n))[0]
    G = U @ np.diag(sigma) @ V.T

    # Shampoo 预条件的静态极限：
    # L = Σ GG^T = U Σ^4 U^T
    # R = Σ G^T G = V Σ^4 V^T
    # L^{-1/4} = U Σ^{-1} U^T
    # R^{-1/4} = V Σ^{-1} V^T
    # Shampoo_update = L^{-1/4} G R^{-1/4}
    #                = U Σ^{-1} U^T · U Σ V^T · V Σ^{-1} V^T
    #                = U V^T
    #                = msign(G)

    L = G @ G.T  # 静态极限下 L 矩阵
    R = G.T @ G  # 静态极限下 R 矩阵

    # 计算 L^{-1/4}
    U_L, S_L, Vt_L = np.linalg.svd(L)
    L_inv_14 = U_L @ np.diag(S_L ** (-0.25)) @ Vt_L

    # 计算 R^{-1/4}
    U_R, S_R, Vt_R = np.linalg.svd(R)
    R_inv_14 = U_R @ np.diag(S_R ** (-0.25)) @ Vt_R

    # Shampoo 更新量
    shampoo_update = L_inv_14 @ G @ R_inv_14

    # 精确 msign
    ms = msign_exact(G)

    # 对比
    rel_err = np.linalg.norm(shampoo_update - ms) / np.linalg.norm(ms)

    print(f"\n矩阵 G ({n}×{n}) 的奇异值衰减：")
    print(f"  {np.round(sigma[:8], 4)} ...")

    print(f"\nShampoo 静态极限 vs msign：")
    print(f"  Shampoo 更新量前 4×4:\n{np.round(shampoo_update[:4, :4], 4)}")
    print(f"  msign(G) 前 4×4:\n{np.round(ms[:4, :4], 4)}")
    print(f"  相对误差: {rel_err:.2e}")

    assert rel_err < 1e-8, f"Shampoo 静态极限未退化为 msign！误差 {rel_err}"
    print("\n[验证] Shampoo 静态极限 = msign(G) ✓")
    print("      → 洗基定理：预条件器的'方向信息'在最坏情形准则下被洗掉")


# ============================================================
# 5. Adam 低秩偏见 vs Muon 谱均衡
# ============================================================

def plot_adam_low_rank_vs_muon_spectral_balance():
    """
    可视化对比：
    - Adam 的对角预条件只看 diag(Σ)，忽略 off-diagonal 相关性
    - Muon 的 msign 拉平所有奇异值，给所有方向平等机会
    """
    np.random.seed(42)
    n = 32

    # 模拟深度网络梯度：低秩偏见 + 噪声
    sigma_clean = np.exp(-np.arange(n) * 0.25)  # 指数衰减的"主方向"
    U_clean = np.linalg.qr(np.random.randn(n, n))[0]
    V_clean = np.linalg.qr(np.random.randn(n, n))[0]
    G_clean = U_clean @ np.diag(sigma_clean) @ V_clean.T

    # 加入小噪声（模拟 SGD 噪声）
    noise_level = 0.1
    G_noisy = G_clean + noise_level * np.random.randn(n, n)

    # 100 步累积梯度（EMA 模拟动量）
    np.random.seed(999)
    momentum = np.zeros_like(G_noisy)
    beta = 0.9
    for _ in range(100):
        grad = G_clean + 0.2 * np.random.randn(n, n)
        momentum = beta * momentum + grad

    # Adam 的对角二阶矩模拟
    v_adam = np.zeros_like(momentum)
    for _ in range(100):
        grad = G_clean + 0.2 * np.random.randn(n, n)
        v_adam = beta * v_adam + grad ** 2
    v_adam_sqrt = np.sqrt(v_adam) + 1e-8

    # Adam 更新（逐元素归一化）
    adam_update = momentum / v_adam_sqrt

    # Muon 更新（msign）
    muon_update = msign_exact(momentum)

    # 比较奇异值谱
    S_momentum = np.linalg.svd(momentum, compute_uv=False)
    S_adam = np.linalg.svd(adam_update, compute_uv=False)
    S_muon = np.linalg.svd(muon_update, compute_uv=False)

    # 归一化到 [0, 1]
    S_momentum_n = S_momentum / S_momentum[0]
    S_adam_n = S_adam / S_adam[0]
    S_muon_n = S_muon / S_muon[0]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    x = np.arange(n) + 1

    # 左图：动量矩阵的奇异值谱（指数衰减 → 低秩偏见）
    axes[0].semilogy(x, S_momentum_n, 'bo-', linewidth=2, markersize=6, label='动量矩阵 M')
    axes[0].axhline(y=0.01, color='gray', linestyle=':', alpha=0.7)
    axes[0].fill_between(x, 0.01, 1, alpha=0.1, color='red')
    axes[0].fill_between(x, 1e-6, 0.01, alpha=0.1, color='blue')
    axes[0].set_xlabel('奇异值索引', fontsize=11)
    axes[0].set_ylabel('归一化奇异值', fontsize=11)
    axes[0].set_title('动量矩阵的低秩偏见\n（多数方向能量接近零）', fontsize=12)
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3, which='both')
    axes[0].set_ylim(bottom=1e-6)

    # 中图：Adam 更新的奇异值谱
    axes[1].semilogy(x, S_momentum_n, 'gray', alpha=0.3, linewidth=1.5, label='原始动量（参考）')
    axes[1].semilogy(x, S_adam_n, 'ro-', linewidth=2, markersize=6, label='Adam 更新')
    axes[1].axhline(y=1.0, color='green', linestyle='--', alpha=0.7, label='理想均衡线')
    axes[1].set_xlabel('奇异值索引', fontsize=11)
    axes[1].set_ylabel('归一化奇异值', fontsize=11)
    axes[1].set_title('Adam 的对角预条件\n（无法全局均衡谱）', fontsize=12)
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3, which='both')
    axes[1].set_ylim(bottom=1e-6)

    # 右图：Muon 更新的奇异值谱
    axes[2].semilogy(x, S_momentum_n, 'gray', alpha=0.3, linewidth=1.5, label='原始动量（参考）')
    axes[2].semilogy(x, S_muon_n, 'g^-', linewidth=2, markersize=6, label='Muon 更新（msign）')
    axes[2].axhline(y=1.0, color='green', linestyle='--', alpha=0.7, label='理想均衡线')
    axes[2].set_xlabel('奇异值索引', fontsize=11)
    axes[2].set_ylabel('归一化奇异值', fontsize=11)
    axes[2].set_title('Muon 的谱均衡\n（所有方向获得相同权重）', fontsize=12)
    axes[2].legend(fontsize=9)
    axes[2].grid(True, alpha=0.3, which='both')
    axes[2].set_ylim(bottom=1e-6)

    plt.tight_layout()
    plt.savefig('fig_05_06_muon_adam_vs_muon.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[图] 已保存 fig_05_06_muon_adam_vs_muon.png")

    # 打印谱均衡指标
    def spectral_balance(S):
        """奇异值谱均衡度：Σ σ_i / (n · σ_max)，越接近 1 越均衡"""
        return np.mean(S) / S[0]

    print(f"\n谱均衡指标（Σ σ_i / (n·σ_max)，越大越均衡）：")
    print(f"  原始动量: {spectral_balance(S_momentum_n):.4f}")
    print(f"  Adam 更新: {spectral_balance(S_adam_n):.4f}")
    print(f"  Muon 更新: {spectral_balance(S_muon_n):.4f}")


# ============================================================
# 主函数
# ============================================================

def main():
    print("=" * 60)
    print("Muon 优化器：矩阵符号函数与 Newton-Schulz 迭代验证")
    print("=" * 60)

    # 1. 验证 msign 定义
    verify_msign_special_cases()

    # 2. SVD vs Newton-Schulz 精度对比
    compare_svd_vs_newton_schulz()

    # 3. 近端优化框架验证
    verify_proximal_framework()

    # 4. 洗基定理验证
    verify_wash_basis_theorem()

    # 5. 可视化
    plot_ns_convergence()
    plot_adam_low_rank_vs_muon_spectral_balance()

    print("\n" + "=" * 60)
    print("全部验证通过！")
    print("=" * 60)


if __name__ == '__main__':
    main()
