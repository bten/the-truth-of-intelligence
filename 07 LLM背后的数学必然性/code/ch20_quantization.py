"""验证 micronet 的核心：低比特定量化的误差-码本权衡与二值化位运算。

量化把浮点权重/激活压缩到低比特码本：
    q = clip(round(x / s), -2^{b-1}, 2^{b-1}-1),  x_hat = s * q
s 是量化步长。本质是"在有限码本下最小化量化误差"。二值网络 w∈{-1,+1} 时
乘加退化为 XNOR-popcount，复杂度从乘加降到位运算。

本脚本纯 NumPy 验证：
1. 量化步长 s 与比特数 b 对 MSE 的影响：b 越大误差越小（误差 ~ s^2/12 均匀量化噪声）；
2. 二值权重量化误差上界：E[(x-s*sign(x))^2] = E[x^2] - s*E|x| 的最小化；
3. 信息论码本容量：b 比特码本每元素 b bits，相对 FP32 压缩 32/b 倍；
4. 二值点积用 XNOR-popcount（bitcount）与浮点点积一致。
"""
import os
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(51)

x = rng.normal(0, 1, 200000)


def quantize(x, b, s=None):
    if b == 1:
        # 二值：q ∈ {-1,+1}，对称量化，最优缩放 s=E|x|
        if s is None:
            s = np.mean(np.abs(x))
        return s * np.sign(x), s
    qmax = 2 ** (b - 1) - 1
    qmin = -2 ** (b - 1)
    if s is None:
        s = x.max() / qmax  # 用动态范围定步长
    q = np.clip(np.round(x / s), qmin, qmax)
    return s * q, s


# ---- 1. 比特数 b 对 MSE ----
print("=== 1. 量化比特数 vs 误差 ===")
bs = [1, 2, 3, 4, 6, 8]
mses = []
for b in bs:
    xh, s = quantize(x, b)
    mse = np.mean((x - xh) ** 2)
    mses.append(mse)
    # 理论均匀量化噪声 s^2/12（饱和区外另有裁剪误差）
    print(f"b={b}: MSE={mse:.6f}, 步长 s={s:.4f}, 理论 s^2/12={s**2/12:.6f}")

# ---- 2. 二值权重最优缩放 ----
print("\n=== 2. 二值量化最优缩放 s* ===")
# 最小化 E[(x - s*sign(x))^2] = E[x^2] - 2s E|x| + s^2 ⟹ s* = E|x|
s_opt = np.mean(np.abs(x))
err_opt = np.mean((x - s_opt * np.sign(x)) ** 2)
s_naive = 1.0
err_naive = np.mean((x - s_naive * np.sign(x)) ** 2)
print(f"s*=E|x|={s_opt:.4f}: MSE={err_opt:.6f}; s=1.0: MSE={err_naive:.6f}")
print(f"最优缩放降低误差 {(1-err_opt/err_naive)*100:.1f}%")

# ---- 3. 码本容量/压缩比 ----
print("\n=== 3. 码本容量与压缩比 ===")
for b in [1, 2, 4, 8]:
    print(f"b={b}: 每元素 {b} bits, 相对 FP32 压缩 {32/b:.0f}×, 码本大小 {2**b}")

# ---- 4. 二值 XNOR-popcount 点积 ----
print("\n=== 4. 二值点积 = XNOR-popcount ===")
n = 512
a = np.sign(rng.normal(size=n))
w = np.sign(rng.normal(size=n))
# 浮点点积
dot_float = a @ w
# XNOR-popcount：同号计 +1，异号计 -1 → popcount 关系 dot = 2*same - n
same = np.sum(a == w)
dot_xnor = 2 * same - n
print(f"浮点点积 = {dot_float:.0f}, XNOR-popcount = {dot_xnor}, 差 = {abs(dot_float-dot_xnor):.2e}")

# ---- 可视化 ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
ax = axes[0]
ax.semilogy(bs, mses, 'o-', color='tab:blue')
ax.set_xlabel('比特数 b'); ax.set_ylabel('量化 MSE'); ax.set_title('(a) b↑ 误差指数下降'); ax.grid(alpha=0.3)

ax = axes[1]
ss = np.linspace(0.2, 2.0, 100)
errs = [np.mean((x - s * np.sign(x)) ** 2) for s in ss]
ax.plot(ss, errs, color='tab:red')
ax.axvline(s_opt, color='k', ls='--', label=f's*=E|x|={s_opt:.2f}')
ax.set_xlabel('缩放 s'); ax.set_ylabel('二值 MSE'); ax.set_title('(b) 二值最优缩放'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[2]
sample = x[:2000]
ax.plot(sample[:300], 'k-', lw=1, alpha=0.5, label='原始')
ax.plot((quantize(sample, 2)[0])[:300], 'tab:blue', lw=1, alpha=0.8, label='2-bit 量化')
ax.set_title('(c) 2-bit 量化效果'); ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'fig_07_20_quantization.png'), dpi=130, bbox_inches='tight')
print("配图已保存")
