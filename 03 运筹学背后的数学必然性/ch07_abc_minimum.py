# -*- coding: utf-8 -*-
"""
自然数集中 N = ab + c 时 a + b + c 的最小值
  - 目标等价于 min (N - ab + a + b)，a,b 为非负整数；
  - 朴素算法遍历 a <= sqrt(N)，复杂度 O(sqrt(N))；
  - 换参数 p=a+b、q=b-a，4N - p^2 + q^2 = 4c，搜索区间缩到 O(N^(1/4))。

参考：苏剑林《自然数集中 N = ab + c 时 a + b + c 的最小值》
      https://spaces.ac.cn/archives/9775

运行：python ch07_abc_minimum.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
try:
    fm.fontManager.addfont('C:/Windows/Fonts/simhei.ttf')
    plt.rcParams['font.sans-serif'] = ['SimHei']
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']


def brute(N):
    """遍历 a <= sqrt(N)，O(sqrt(N)) 求精确最小值。"""
    best = (10 ** 18, 0, 0, 0)
    for a in range(1, int(np.sqrt(N)) + 1):
        b = N // a
        c = N - a * b
        S = a + b + c
        if S < best[0]:
            best = (S, a, b, c)
    return best


def fast(N):
    """新参数化：p=a+b，q=b-a，只搜索 sqrt(N) 附近 O(N^(1/4)) 个 p。"""
    p0 = int(np.floor(2.0 * np.sqrt(N)))
    pmax = int(np.ceil(2.0 * np.sqrt(N) + 2.0 + np.sqrt(1.0 + 4.0 * np.sqrt(N))))
    best = (10 ** 18, 0, 0, 0)
    for p in range(max(2, p0 - 3), pmax + 3):
        if p * p <= 4 * N:
            q = 0 if p % 2 == 0 else 1
        else:
            q = int(np.ceil(np.sqrt(p * p - 4 * N)))
            if (q - p) % 2 != 0:
                q += 1
        c = (4 * N - p * p + q * q) // 4
        if c < 0:
            continue
        a, b = (p - q) // 2, (p + q) // 2
        if a <= 0 or a * b + c != N:
            continue
        S = a + b + c
        if S < best[0]:
            best = (S, a, b, c)
    return best


def naive_sqrt(N):
    """只试 a = floor(sqrt N) 与相邻值的朴素猜测。"""
    a = int(np.sqrt(N))
    best = (10 ** 18, 0, 0, 0)
    for aa, bb in [(a, a), (a, N // a), (a, a + 1), (a + 1, a), (a + 1, a + 1)]:
        if aa * bb > N:
            continue
        c = N - aa * bb
        S = aa + bb + c
        if S < best[0]:
            best = (S, aa, bb, c)
    return best


N = 130
b0, f0, v0 = brute(N), fast(N), naive_sqrt(N)
print("N=130 的精确最优：a=%d, b=%d, c=%d, S=%d" % (b0[1], b0[2], b0[3], b0[0]))
print("新参数化搜索：      a=%d, b=%d, c=%d, S=%d" % (f0[1], f0[2], f0[3], f0[0]))
print("sqrt 附近朴素猜测：  a=%d, b=%d, c=%d, S=%d（差 %d）"
      % (v0[1], v0[2], v0[3], v0[0], v0[0] - b0[0]))

# 区间上的一致性
Ns = np.arange(100, 3001)
mis = 0
for x in Ns:
    b1, f1 = brute(x), fast(x)
    if b1[0] != f1[0]:
        mis += 1
print("\nN=100..3000：快速算法与精确枚举的最优值不一致次数 = %d" % mis)

# 朴素平方根猜测的次优程度
excess = []
for x in Ns:
    b1 = brute(x)
    v1 = naive_sqrt(x)
    excess.append(v1[0] - b1[0])
excess = np.array(excess)
print("朴素平方根猜测：次优比例 %.2f%%，最大超出 %d（N=%d）"
      % (100 * np.mean(excess > 0), excess.max(), Ns[np.argmax(excess)]))

# 搜索规模对比
print("\n搜索候选数对比：")
for x in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6):
    nb = int(np.sqrt(x))
    p0 = int(np.floor(2 * np.sqrt(x)))
    pmax = int(np.ceil(2 * np.sqrt(x) + 2 + np.sqrt(1 + 4 * np.sqrt(x))))
    print("  N=%-8d 精确枚举 %4d 个，新参数化 %3d 个，比值 %.1f"
          % (x, nb, pmax - p0 + 6, nb / float(pmax - p0 + 6)))

# 双对数斜率
Ns_log = np.array([10 ** 3, 3 * 10 ** 3, 10 ** 4, 3 * 10 ** 4, 10 ** 5, 3 * 10 ** 5, 10 ** 6])
cnt_b = [int(np.sqrt(x)) for x in Ns_log]
cnt_f = [int(np.ceil(2 * np.sqrt(x) + 2 + np.sqrt(1 + 4 * np.sqrt(x)))) - int(np.floor(2 * np.sqrt(x))) + 6
         for x in Ns_log]
sb = np.polyfit(np.log(Ns_log), np.log(cnt_b), 1)[0]
sf = np.polyfit(np.log(Ns_log), np.log(cnt_f), 1)[0]
print("\n候选数随 N 的增长指数：精确枚举 %.4f，新参数化 %.4f" % (sb, sf))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
axes[0].scatter(Ns, excess, s=3, alpha=0.5)
axes[0].set_xlabel('N')
axes[0].set_ylabel('朴素猜测 S - 最优 S')
axes[0].set_title('平方根附近猜测的次优程度')
axes[0].grid(alpha=0.3)

axes[1].loglog(Ns_log, cnt_b, 'k-o', label='精确枚举 O(sqrt N)')
axes[1].loglog(Ns_log, cnt_f, 'b-o', label='新参数化 O(N^{1/4})')
axes[1].set_xlabel('N')
axes[1].set_ylabel('候选个数')
axes[1].set_title('搜索规模的复杂度')
axes[1].legend()
axes[1].grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('fig_03_07_abc_min.png', dpi=150, bbox_inches='tight')
print("\n图片已保存：fig_03_07_abc_min.png")
