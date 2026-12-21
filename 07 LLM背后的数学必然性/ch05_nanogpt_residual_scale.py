"""验证 build-nanogpt 的关键训练动力学：残差流的 1/sqrt(2L) 初始化缩放。

karpathy 的 build-nanogpt 从空文件逐 commit 复现 GPT-2，其中一个关键细节是
残差分支（MLP/Attention 输出投影）的权重初始化要乘 1/sqrt(2*L)：
    x_{l+1} = x_l + f(x_l)
由于残差分支本身依赖 x（f(x)=xW，方差∝x 的方差），每层方差按乘法因子
(1+σ²) 增长，L 层后方差 ≈ (1+σ²)^L（指数级联，不是线性累加）。
乘 1/sqrt(2L) 后 σ²=1/(2L)，L 层后方差 ≈ (1+1/(2L))^L → e^(1/2)≈1.65，
保持稳定不爆炸。这解释了 GPT-2/Transformer 深层堆叠训练的稳定性来源。
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(12)
B, d, L = 4096, 768, 48          # batch, 维度, 层数
x = np.random.randn(B, d)         # 初始残差流，方差≈1


def residual_forward(x, L, scale):
    """逐层残差流：x ← x + scale·(随机线性投影)。记录每层方差。"""
    variances = [x.var()]
    for l in range(L):
        W = np.random.randn(d, d) / np.sqrt(d)   # 标准初始化，输出方差≈输入方差
        delta = x @ W * scale
        x = x + delta
        variances.append(x.var())
    return np.array(variances)

# 情形1：无缩放（scale=1），方差线性爆炸
var_raw = residual_forward(x.copy(), L, scale=1.0)
# 情形2：1/sqrt(2L) 缩放，方差稳定
var_scaled = residual_forward(x.copy(), L, scale=1.0 / np.sqrt(2 * L))

print(f"层数 L={L}, 维度 d={d}")
print(f"无缩放: 第1层方差={var_raw[1]:.3f}, 第{L}层方差={var_raw[-1]:.3e} (≈2^L，指数爆炸)")
print(f"1/√(2L) 缩放: 第1层方差={var_scaled[1]:.3f}, 第{L}层方差={var_scaled[-1]:.3f} (≈e^0.5，稳定)")
print(f"理论预测: 无缩放≈2^{L}={2**L:.3e}, 有缩放≈e^0.5={np.exp(0.5):.3f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
layers = np.arange(L + 1)
axes[0].plot(layers, var_raw, 'r-', lw=2.5, label='无缩放 (scale=1)')
axes[0].plot(layers, var_scaled, 'b-', lw=2.5, label='1/√(2L) 缩放')
axes[0].axhline(np.exp(0.5), color='g', ls='--', label=f'理论稳定值 e^0.5≈{np.exp(0.5):.2f}')
axes[0].set_xlabel('残差层数'); axes[0].set_ylabel('残差流方差')
axes[0].set_title('残差流方差：无缩放指数爆炸 vs 缩放后稳定'); axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(layers, np.log10(var_raw), 'r-', lw=2, label='无缩放')
axes[1].plot(layers, np.log10(var_scaled), 'b-', lw=2, label='1/√(2L) 缩放')
axes[1].set_xlabel('残差层数'); axes[1].set_ylabel('log10(方差)')
axes[1].set_title('对数尺度看方差增长趋势'); axes[1].legend(); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('fig_07_05_nanogpt_residual_scale.png', dpi=150)
plt.show()
