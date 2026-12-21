"""
低精度Attention可能存在有偏的舍入误差
参考：苏剑林《低精度Attention可能存在有偏的舍入误差》
      https://spaces.ac.cn/archives/11371

机制（"两大一小"）：
  两个同号、同指数的 BF16 数相加发生进位时，若被舍去的尾数恰好停在
  BF16 的中点，RNE（向偶舍入）会按"偶数"方向舍入，误差 ±0.5 ulp 各半，平均为零。
  但若再叠加一个极小的同号余项（量级在 FP32 尾数范围内），
  被舍去的尾数就被推过中点，于是总是向上舍入，平均偏差变成 +0.5 ulp。
  Attention 的 "少数 p≈1 + 大量 p≈0" 与 V 的各向异性，恰好满足该条件。

本脚本构造"和恰好落在 BF16 中点"的 BF16 数对，验证：
  (a) 无余项：RNE 平均偏差≈0；有极小余项：平均偏差≈+0.5 ulp；
  (b) 余项只要大于 FP32 ulp、小于 BF16 ulp，就足以翻转舍入方向。

运行：python ch05_lowprec_attention_bias.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']


def to_bf16(x):
    """float32 -> bfloat16（round-to-nearest-even），仍以 float32 存储。"""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFF0000
    return u.view(np.float32)


RNG = np.random.default_rng(0)
TRIALS = 200000
ULP = 2.0 ** -6          # [2,4) 区间内 BF16 的 ulp

# 构造 a=1+ma/128, b=1+mb/128，使 ma+mb>=128（进位）且为奇数（恰在中点）
ma = RNG.integers(0, 128, TRIALS)
mb = RNG.integers(0, 128, TRIALS)
mask = (ma + mb >= 128) & ((ma + mb) % 2 == 1)
ma, mb = ma[mask], mb[mask]
a = 1.0 + ma / 128.0
b = 1.0 + mb / 128.0
s = a + b

c = RNG.uniform(1e-6, 1e-5, size=len(a))
exact = s + c
err_fixed = (to_bf16(s) - s) / ULP
err_naive = (to_bf16(exact) - exact) / ULP

print('=== 中点数对的平均舍入偏差 ===')
print(f'  无余项（RNE 平局）: {err_fixed.mean():+.4f} ulp')
print(f'  加极小余项        : {err_naive.mean():+.4f} ulp')
print(f'  余项翻转比例      : {np.mean(to_bf16(exact) != to_bf16(s)):.4f}')

# 余项量级扫描
scales = [1e-8, 1e-7, 3e-7, 1e-6, 1e-5, 1e-4]
flip, bias = [], []
for sc in scales:
    cc = np.full(len(a), sc * ULP)
    e = to_bf16(s + cc)
    flip.append(float(np.mean(e != to_bf16(s))))
    bias.append(float(np.mean((e - (s + cc)) / ULP)))

print('=== 余项量级 vs 翻转比例 / 偏差 ===')
for sc, f, bb in zip(scales, flip, bias):
    print(f'  c={sc:.0e}*ulp: 翻转 {f:.3f}, 偏差 {bb:+.4f} ulp')

# 显式的二进制"两大一小"例子
ma0, mb0 = 64, 65                      # 64+65=129，奇数，进位
a0, b0 = 1 + ma0 / 128, 1 + mb0 / 128
c0 = 1e-6
print('=== 显式例子 ===')
print(f'  a={a0:.8f}, b={b0:.8f}, a+b={a0+b0:.8f}')
print(f'  bf16(a+b)   = {float(to_bf16(a0+b0)):.8f}')
print(f'  bf16(a+b+c) = {float(to_bf16(a0+b0+c0)):.8f}  (c={c0:g})')

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].bar(['无余项', '加极小余项'], [err_fixed.mean(), err_naive.mean()],
            color=['tab:blue', 'tab:red'])
axes[0].axhline(0, color='k', lw=0.8)
axes[0].set_ylabel('平均舍入偏差 (ulp)')
axes[0].set_title('(a) 极小余项破坏 RNE 的零偏')

axes[1].semilogx(scales, flip, 'o-', label='舍入方向翻转比例')
axes[1].semilogx(scales, bias, 's--', label='平均偏差 (ulp)')
axes[1].axhline(0, color='k', lw=0.8)
axes[1].set_xlabel('余项相对 BF16 ulp 的量级')
axes[1].set_ylabel('比例 / 偏差')
axes[1].set_title('(b) 只要大于 FP32 ulp 就能翻转')
axes[1].legend()
axes[1].grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('fig_07_05_lowprec_attention_bias.png', dpi=150)
plt.close()
print('图片已保存: fig_07_05_lowprec_attention_bias.png')
