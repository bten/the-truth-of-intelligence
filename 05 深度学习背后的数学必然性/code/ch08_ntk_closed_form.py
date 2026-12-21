"""
neural-tangents——NTK/NNGP 与闭式训练动力学

依据仓库：google/neural-tangents（Novak et al., ICLR 2020）
核心（与书中"NTK 无限宽定理"互补的角度：从定理到可计算的训练轨迹）：
  无限宽网络等价于高斯过程：
    - NNGP 核 = 贝叶斯无限网络的先验协方差
    - NTK 核 Θ(x,x') = ∂f/∂θ · ∂f'/∂θ（梯度内积）
  在 MSE + 连续梯度流下，无限宽网络的输出有闭式解：
    f_t = (I - e^{-ηΘt}) y   （训练集上，零初始化）
    任意时刻 t 的预测 = 核回归；t→∞ 收敛到 f_∞ = y（可插值）
  这把"训练"变成"解一个线性系统"，训练动力学完全由核谱决定。

本脚本用纯 NumPy 验证：
  1) 解析构造 NTK 核（线性网络 + NTK 参数化，核 = x·x'/d 的闭式）；
  2) 闭式训练轨迹 f_t = (I-e^{-ηΘt})y 与逐步梯度下降数值积分一致；
  3) 核谱分解：大特征值方向（低频）学得快，小特征值方向（高频）学得慢——谱偏置的来源。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

rng = np.random.default_rng(9)

# ============ 1) 构造 NTK 核（单层线性网络，NTK 参数化）============
# f(x) = (1/sqrt(d)) W x，W_ij ~ N(0,1)
# NTK: Θ(x,x') = E[∂f/∂W · ∂f'/∂W] = (x·x')/d × d? 对线性网络 Θ(x,x') = x·x'（NTK 参数化下与 d 无关）
n, d = 8, 20
X = rng.normal(size=(n, d))
X = X / np.sqrt(d)                      # NTK 参数化缩放
K = X @ X.T                             # NTK 核矩阵（线性网络闭式）
y = np.sin(X @ rng.normal(size=d))      # 目标函数

print(f"NTK 核矩阵 Θ 形状 {K.shape}，特征值范围 [{np.linalg.eigvalsh(K).min():.3f}, {np.linalg.eigvalsh(K).max():.3f}]")

# ============ 2) 闭式训练轨迹 vs 数值梯度下降 ============
eta = 0.5
T = 30.0
t_grid = np.linspace(0, T, 100)

# 闭式解：f_t = (I - exp(-eta*K*t)) y（零初始化，MSE，连续梯度流）
eigvals, eigvecs = np.linalg.eigh(K)
def closed_form(t):
    coef = 1 - np.exp(-eta * eigvals * t)
    return eigvecs @ (coef * (eigvecs.T @ y))

# 数值积分（离散梯度下降，步长 h），记录每步状态后用插值对齐到 t_grid
h = 0.005
steps = int(T / h)
f_num = np.zeros(n)
ts_num, fs_num = [0.0], [f_num.copy()]
for s in range(steps):
    grad = K @ (f_num - y)              # ∇_f MSE = K(f-y)（NTK 动力学）
    f_num = f_num - eta * h * grad
    ts_num.append((s+1) * h); fs_num.append(f_num.copy())
ts_num = np.array(ts_num); fs_num = np.array(fs_num)
# 用插值对齐到 t_grid（避免浮点边界导致点数差 1）
num_at_grid = np.array([np.interp(t_grid, ts_num, fs_num[:, j]) for j in range(n)]).T

# 误差对比
errs = [np.max(np.abs(closed_form(t) - num)) for t, num in zip(t_grid, num_at_grid)]
print(f"闭式解 vs 数值梯度下降 最大误差 = {max(errs):.2e}")
print(f"t=0: ||f-y|| = {np.linalg.norm(y):.3f}; t={T}: ||f-y|| = {np.linalg.norm(closed_form(T)-y):.3f}")

# ============ 3) 核谱分解：不同特征值方向的学习速度 ============
# 闭式解在特征空间：f_t 的模态 k 系数 = (1-e^{-ηλ_k t}) * y_k
# 学习时间常数 τ_k = 1/(η λ_k)：大 λ 学得快（低频），小 λ 学得慢（高频）
proj = eigvecs.T @ y
tau = 1.0 / (eta * np.maximum(eigvals, 1e-12))
print("\n核谱与学习时间常数 τ=1/(ηλ)：")
for i in [0, 1, 3, 7]:
    print(f"  λ_{i}={eigvals[i]:.4f} → τ={tau[i]:8.2f}（{'快' if tau[i]<5 else '慢'}）")

# ============ 绘图 ============
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

# 图1：NTK 核矩阵
im = axes[0].imshow(K, cmap='coolwarm', vmin=-K.max(), vmax=K.max())
axes[0].set_title('NTK 核矩阵 $\\Theta=X X^\\top/d$'); plt.colorbar(im, ax=axes[0], fraction=0.046)

# 图2：闭式 vs 数值训练轨迹（训练集损失）
loss_closed = [np.linalg.norm(closed_form(t)-y)**2 for t in t_grid]
loss_num = [np.linalg.norm(num-y)**2 for num in num_at_grid]
axes[1].plot(t_grid, loss_closed, 'b-', lw=2, label='闭式解')
axes[1].plot(t_grid, loss_num, 'r--', lw=1.5, label='数值梯度下降')
axes[1].set_xlabel('训练时间 $t$'); axes[1].set_ylabel(r'训练损失 $\|f_t-y\|^2$')
axes[1].set_title('闭式训练动力学 vs 数值积分'); axes[1].legend(); axes[1].grid(alpha=0.3)

# 图3：不同模态的学习速度（谱偏置）
colors = plt.cm.viridis(np.linspace(0, 1, n))
for i in range(n):
    mode_curve = (1 - np.exp(-eta * eigvals[i] * t_grid)) * proj[i]
    axes[2].plot(t_grid, mode_curve, color=colors[i], lw=1.5, alpha=0.8,
                 label=f'λ={eigvals[i]:.2f}')
axes[2].set_xlabel('训练时间 $t$'); axes[2].set_ylabel('模态系数')
axes[2].set_title('核谱决定学习速度：大λ先学，小λ后学'); axes[2].legend(fontsize=7, ncol=2); axes[2].grid(alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'fig_05_08_ntk_closed_form.png')
plt.savefig(out, dpi=130, bbox_inches='tight')
print(f"\n配图已保存：{out}")
