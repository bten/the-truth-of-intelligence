"""均值不等式的巧妙证明、数字谜题与小数的二进制表示。
对应文章：archives/1716, 1921, 1922, 1907
"""
import numpy as np
from fractions import Fraction
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))  # 图片保存到脚本所在分册目录

# 1) AM-GM：算术平均 >= 几何平均，随机抽样验证
rng = np.random.default_rng(2026)
viol = 0
for _ in range(10000):
    x = rng.uniform(0.01, 10, 5)
    if x.mean() < np.prod(x)**(1/5) - 1e-12:
        viol += 1
print('AM-GM 10000 次抽样违例数 =', viol)
# 等号当且仅当全相等
print('全相等时 AM=GM =', np.mean([2,2,2,2]), np.prod([2,2,2,2])**0.25)

# 2) 数字谜题「有多少个5」：数字和 104，乘 2 后数字和 100。
# 数字和 mod 9 不变：n 与 2n 的数字和同余 mod 9。104 mod 9 = 5，100 mod 9 = 1，
# 二者不同余 -> 需要借位来补：每发生一次借位，数字和增加 9 - 1 = 8... 
# 实际：S(2n) = 2S(n) - 9*(借位总数)。 100 = 2*104 - 9*c => c = 108/9 = 12
Sn, S2n = 104, 100
c = (2*Sn - S2n)//9
print('数字谜题：所需借位次数 c =', c, '（须为整数）', (2*Sn-S2n) % 9 == 0)

# 3) 「有多少位数字」：数字和为 900、2 倍后仍为 900，各位仅 3/4/5/6。
# 同理 S(2n)=2S(n)-9c = 900 -> c = 900/9 = 100 次借位。
print('第二题借位次数 =', (2*900-900)//9)

# 4) 小数的二进制：0.1 的二进制展开（乘 2 取整）
def binary_fraction(x, n=20):
    bits = []
    for _ in range(n):
        x *= 2
        bits.append(int(x))
        x -= int(x)
    return ''.join(map(str, bits))
for x in [0.5, 0.25, 0.1, 0.2]:
    print('十进制 %.2f -> 二进制 0.%s' % (x, binary_fraction(x)))
# 验证 0.1 的前 20 位近似
bits = binary_fraction(0.1, 20)
val = sum(int(b)*2**(-(i+1)) for i, b in enumerate(bits))
print('截断近似 =', val, ' 与 0.1 差 =', abs(val-0.1))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
for _ in range(30):
    x = rng.uniform(0.1, 5, 5)
    ax.plot(x, [x.mean()]*5, 'o-', alpha=.3)
    ax.plot(x, [np.prod(x)**0.2]*5, 's-', alpha=.3)
ax.set_title('均值不等式 AM ≥ GM（1716）'); ax.grid(alpha=.3)
ax = axes[1]
power = np.arange(1, 21)
val = np.array([int(bits[i])*2**(-(i+1)) for i in range(20)])
ax.bar(power, val, color='#1f77b4')
ax.plot(np.cumsum(val), 'ro-', label='累积近似')
ax.axhline(0.1, color='g', ls='--', label='0.1')
ax.set_xlabel('二进制位'); ax.legend(fontsize=8); ax.grid(alpha=.3)
ax.set_title('0.1 的二进制展开（1907）')
fig.tight_layout(); fig.savefig('fig_01_02_mean_inequality_digits.png', dpi=120)
print('图片已保存 fig_01_02_mean_inequality_digits.png')
