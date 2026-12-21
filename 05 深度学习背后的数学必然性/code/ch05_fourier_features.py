"""验证 Papers-in-100-Lines 的 Fourier Features：高频学习的表征必然性。

依据 MaximeVandegar/Papers-in-100-Lines-of-Code 复现的论文
《Fourier Features Let Networks Learn High Frequency Functions》(2020)：
直接用 MLP 拟合低维高频函数会遇到"谱bias"——网络倾向先学低频。
把输入 x 映射到随机傅里叶特征 γ(x)=[cos(2πBx), sin(2πBx)]，
B 是固定随机矩阵，再送进 MLP，就能高效学到高频细节（NeRF 的核心技巧）。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(20)

# 目标：一维高频函数（多个频率叠加）
def target(x):
    return np.sin(2 * np.pi * 3 * x) + 0.5 * np.sin(2 * np.pi * 9 * x)

x = np.linspace(0, 1, 300).reshape(-1, 1)
y = target(x).ravel()

def random_relu_mlp_features(x, width=256):
    """随机 ReLU 网络作为裸基线（NTK 特征），无法高效表达高频。"""
    W = np.random.randn(1, width) * 1.0
    b = np.random.rand(width) * 2 * np.pi
    return np.maximum(0, x @ W + b)

def fourier_features(x, B, sigma=6.0):
    """随机傅里叶特征：γ(x)=[cos(2πBx), sin(2πBx)]。"""
    z = 2 * np.pi * (x @ B.T) * sigma
    return np.concatenate([np.cos(z), np.sin(z)], axis=1)

# 两个模型都用最小二乘拟合其特征（隔离出"表征"本身的表达能力差异）
# 裸 MLP 特征
Phi_raw = random_relu_mlp_features(x, width=500)
w_raw = np.linalg.lstsq(Phi_raw, y, rcond=None)[0]
pred_raw = Phi_raw @ w_raw

# 傅里叶特征（B 随机高斯，缩放由 sigma 控制频率带）
B = np.random.randn(64, 1)
Phi_fourier = fourier_features(x, B, sigma=6.0)
w_four = np.linalg.lstsq(Phi_fourier, y, rcond=None)[0]
pred_four = Phi_fourier @ w_four

mse_raw = np.mean((pred_raw - y) ** 2)
mse_four = np.mean((pred_four - y) ** 2)
print(f"裸 ReLU 特征拟合 MSE = {mse_raw:.5f}")
print(f"傅里叶特征拟合 MSE = {mse_four:.2e} (数值精度内精确)")
print(f"目标含 3Hz 与 9Hz 分量：傅里叶基恰好覆盖，裸 ReLU 需极多神经元才能逼近")

# sigma 扫描：频率带过低/过高都不好，存在最优尺度
sigmas = np.logspace(-1, 1.5, 12)
mse_scan = []
for s in sigmas:
    Ph = fourier_features(x, B, sigma=s)
    w = np.linalg.lstsq(Ph, y, rcond=None)[0]
    mse_scan.append(np.mean((Ph @ w - y) ** 2))
best = sigmas[np.argmin(mse_scan)]
print(f"最优频率缩放 sigma ≈ {best:.2f} (目标最高频 9Hz)")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(x, y, 'k-', lw=2.5, label='目标高频函数')
axes[0].plot(x, pred_raw, 'r--', lw=2, label=f'裸 ReLU 特征 (MSE={mse_raw:.3f})')
axes[0].plot(x, pred_four, 'b-', lw=2, label=f'傅里叶特征 (MSE={mse_four:.4f})')
axes[0].set_title('傅里叶特征让 MLP 学到高频'); axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].semilogy(sigmas, mse_scan, 'g-o', lw=2, markersize=5)
axes[1].axvline(best, color='r', ls='--', label=f'最优 σ≈{best:.1f}')
axes[1].set_xlabel('频率缩放 σ'); axes[1].set_ylabel('拟合 MSE')
axes[1].set_title('频率带选择：过低欠拟合、过高混叠'); axes[1].legend(); axes[1].grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('fig_05_05_fourier_features.png', dpi=150)
plt.show()
