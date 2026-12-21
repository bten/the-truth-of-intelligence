"""哥德巴赫猜想：数值验证强哥德巴赫与弱（三素数）形式，素数分布。
对应文章：archives/1727
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; os.chdir(os.path.dirname(os.path.abspath(__file__)))  # 图片保存到脚本所在分册目录

N = 20000
sieve = np.ones(N+1, dtype=bool); sieve[:2] = False
for p in range(2, int(N**0.5)+1):
    if sieve[p]: sieve[p*p::p] = False
primes = np.where(sieve)[0]
pset = set(primes.tolist())
print('pi(%d) = %d' % (N, len(primes)))

# 强哥德巴赫：每个偶数是两个素数之和（数值范围内验证）
bad = []
for n in range(4, N+1, 2):
    ok = any((n-p) in pset for p in primes if p <= n//2)
    if not ok: bad.append(n)
print('强哥德巴赫在 [4,%d] 反例 =' % N, bad[:10], ' 共', len(bad))

# 哥德巴赫表示数随偶数增长（大致 ~ n / ln^2 n）
def goldbach_count(n):
    return sum(1 for p in primes if p <= n//2 and (n-p) in pset)
ns = np.array([100, 500, 1000, 5000, 10000])
counts = np.array([goldbach_count(n) for n in ns])
print('部分偶数的哥德巴赫表示数:', dict(zip(ns.tolist(), counts.tolist())))

# 素数定理 pi(n) ~ n/ln n 的相对误差
for n in [100, 1000, 10000]:
    pi_n = np.sum(primes <= n)
    approx = n/np.log(n)
    print('n=%d  pi(n)=%d  n/ln n=%.0f  相对误差=%.3f' % (n, pi_n, approx, abs(pi_n-approx)/pi_n))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
ax = axes[0]
ax.plot(ns, counts, 'o-')
ax.set_xlabel('偶数 n'); ax.set_ylabel('哥德巴赫表示数'); ax.grid(alpha=.3)
ax.set_title('哥德巴赫分拆数增长（1727）')
ax = axes[1]
nn = np.linspace(10, N, 200)
pi_curve = np.array([np.sum(primes <= x) for x in nn])
ax.plot(nn, pi_curve, label='π(n)')
ax.plot(nn, nn/np.log(nn), '--', label='n/ln n')
ax.legend(); ax.grid(alpha=.3); ax.set_title('素数定理')
fig.tight_layout(); fig.savefig('fig_03_08_goldbach.png', dpi=120)
print('图片已保存 fig_03_08_goldbach.png')
