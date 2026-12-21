# -*- coding: utf-8 -*-
"""
第8章 前沿进展配套代码：素数求和与丢番图倒数方程
复现 archives/2612（两百万前素数之和）与 2665（Project Euler 454）：
1) Eratosthenes 筛法：sum(p<=2e6)=142913828922，前 2e6 个素数之和=31381137530481；
2) 1/x+1/y=1/n (0<x<y<=L) 的解可写成 x=k m(m+n), y=k n(m+n), gcd(m,n)=1, m<n；
   用此参数化验证 f(6)=1, f(12)=3, f(1000)=1069。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from math import gcd, isqrt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def sieve(n):
    s = np.ones(n+1, dtype=bool)
    s[:2] = False
    for i in range(2, isqrt(n)+1):
        if s[i]:
            s[i*i::i] = False
    return np.nonzero(s)[0]

primes_2m = sieve(2_000_000)
print('p <= 2e6 的素数个数 =', len(primes_2m), ' 和 =', int(primes_2m.sum()))
print('校验和 142913828922 =', int(primes_2m.sum()) == 142913828922)

# 前 200 万个素数：第 200 万个素数约 32452843，取 33e6 上限
primes_big = sieve(33_000_000)
first_2m = primes_big[:2_000_000]
print('前 2e6 个素数之和 =', int(first_2m.sum()),
      ' 校验 =', int(first_2m.sum()) == 31381137530481,
      ' 第2e6个素数 =', int(first_2m[-1]))

# 倒数方程计数
def f(L):
    total = 0
    limit = isqrt(L)
    for n in range(1, limit+1):
        for m in range(1, n):
            if gcd(m, n) == 1 and n*(n+m) <= L:
                total += L//(n*(n+m))
    return total

for L in [6, 12, 100, 1000]:
    print('f(%d) = %d' % (L, f(L)))

# 小规模暴力校验参数化
L = 200
brute = 0
for x in range(1, L+1):
    for y in range(x+1, L+1):
        if (x*y) % (x+y) == 0:
            brute += 1
print('f(200) 参数化 =', f(200), ' 暴力 =', brute)

xs = np.array([6, 12, 50, 100, 200, 500, 1000])
ys = np.array([f(int(x)) for x in xs])
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
ax[0].hist(primes_2m[:50000] % 10, bins=10, range=(0,10), color='#5470c6')
ax[0].set_title('素数末位分布（前5万）')
ax[1].plot(xs, ys, 'o-', color='#c23531')
ax[1].set_xlabel('L'); ax[1].set_ylabel('f(L)')
ax[1].set_title('倒数方程解数 f(L)')
ax[2].semilogy(np.arange(1, 10001), np.cumsum(primes_2m[:10000]), color='#2f9e44')
ax[2].set_title('素数前缀和增长')
fig.suptitle('筛法与参数化：从 O(L²) 降到 O(L^{3/4})')
fig.tight_layout()
out = os.path.join(BASE_DIR, 'fig_03_08_prime_sums.png')
fig.savefig(out, dpi=140)
print('已生成', out)
