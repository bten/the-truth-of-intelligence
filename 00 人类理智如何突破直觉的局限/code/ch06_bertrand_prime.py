# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：素数之美——所有素数之积与 Bertrand 假设
复现 archives/2789/2800 的核心：
1) ∏_{p≤n} p < 4^{n−1}（归纳法，用 C(2m+1,m) 估计）；
2) Legendre 公式 ν_p(n!)=Σ⌊n/p^k⌋，用于 C(2n,n) 的素因子分析；
3) Bertrand 假设：∀n>1，∃素数 p 使 n<p<2n。
数值验证：对 n=2..2000 验证乘积上界与 Bertrand 假设。
"""
import os
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def sieve(n):
    s = [True]*(n+1); s[0]=s[1]=False
    for i in range(2, math.isqrt(n)+1):
        if s[i]:
            s[i*i::i] = [False]*len(s[i*i::i])
    return [i for i,v in enumerate(s) if v]

N = 3000
primes = sieve(N)

# --- 1) 素数之积上界 ---
log_prod = 0.0
pset = set(primes)
ratios = []
for n in range(2, 1001):
    if n in pset:
        log_prod += math.log(n)
    ratios.append((n, log_prod, (n-1)*math.log(4.0)))
viol = [n for n,lp,lb in ratios if lp >= lb]
print("=" * 62)
print("素数之积 ∏_{p≤n}p < 4^{n−1}（取对数比较）：n=2..1000 违反数 =", len(viol))
print("  n=30: ln∏p=%.4f, ln(4^29)=%.4f → ∏p=%.3g < 4^29"
      % (dict((n,lp) for n,lp,_ in ratios)[30], dict((n,lb) for n,_,lb in ratios)[30],
         math.exp(dict((n,lp) for n,lp,_ in ratios)[30])))

# --- 2) Legendre 公式 ---
def legendre(n, p):
    s = 0; pk = p
    while pk <= n:
        s += n//pk; pk *= p
    return s
# 验证 ν_p(n!) = Σ floor(n/p^k)
def fact_exp(n, p):
    s = 0
    for i in range(2, n+1):
        x = i
        while x % p == 0:
            s += 1; x//=p
    return s
print("=" * 62)
print("Legendre 公式 ν_p(n!)=Σ⌊n/p^k⌋：", all(legendre(100,p)==fact_exp(100,p) for p in [2,3,5,7,11]))
print("  ν_2(100!)=%d, ν_3(100!)=%d" % (legendre(100,2), legendre(100,3)))

# --- 3) Bertrand 假设 ---
pset = set(primes)
bertrand_ok = True
for n in range(2, 2000):
    if not any(n < p < 2*n for p in primes if p < 2*n):
        bertrand_ok = False
        print("  反例 n=", n); break
print("=" * 62)
print("Bertrand 假设：∀n∈[2,2000), ∃素数 p∈(n,2n) =", bertrand_ok)
# 最小的 n 与 2n 间素数
for n in [10, 100, 1000]:
    bp = next(p for p in primes if n < p < 2*n)
    print("  n=%d: 区间(%d,%d) 内最小素数 p=%d" % (n, n, 2*n, bp))

# --- 可视化 ---
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
rn = [n for n,_,_ in ratios]
axes[0].plot(rn, [lp for _,lp,_ in ratios], color='tab:blue', label='ln∏p')
axes[0].plot(rn, [lb for _,_,lb in ratios], '--', color='red', label='(n−1)ln4')
axes[0].set_xlabel('n'); axes[0].set_ylabel('对数'); axes[0].legend(fontsize=8); axes[0].set_title('素数之积 vs 4^(n−1)（取对数）')

ns = list(range(2, 60))
gaps = [next(p for p in primes if n < p < 2*n) - n for n in ns]
axes[1].plot(ns, gaps, 'o-', ms=3, color='tab:green')
axes[1].axhline(0, color='k', lw=0.5)
axes[1].set_xlabel('n'); axes[1].set_ylabel('p−n'); axes[1].set_title('Bertrand：p−n>0 恒成立')

ps = [2,3,5,7]
ns2 = [10, 50, 100, 500]
mat = [[legendre(n,p) for p in ps] for n in ns2]
im = axes[2].imshow(mat, cmap='Blues', aspect='auto')
axes[2].set_xticks(range(4)); axes[2].set_xticklabels(['p=2','p=3','p=5','p=7'])
axes[2].set_yticks(range(4)); axes[2].set_yticklabels(['n=10','n=50','n=100','n=500'])
axes[2].set_title('Legendre：ν_p(n!)'); plt.colorbar(im, ax=axes[2], fraction=0.046)

plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_06_bertrand_prime.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
