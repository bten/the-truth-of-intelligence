# -*- coding: utf-8 -*-
"""
第6章 前沿进展配套代码：有限素域上的乘法群是循环群（高斯构造性证明）
复现科学空间《有限素域上的乘法群是循环群》(archives/3200) 的高斯构造：
找最大阶元素——从一个 r 阶元 a 出发，若 r<p-1，在 ⟨a⟩ 外取 b，
则 ⟨ab⟩ 的阶严格变大，重复直到 p-1 阶（原根）。
数值验证：对若干素数 p 找出原根 g，确认 {g^k mod p} 遍历 Z_p^* 全部 p-1 个元素。
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def order_mod(a, p):
    """a 在 Z_p^* 中的阶"""
    x, k = 1, 0
    while True:
        x = x*a % p
        k += 1
        if x == 1:
            return k

def primitive_root(p):
    """高斯的构造性搜索：逐步提升阶，直到 p-1"""
    cur, r = 1, 1  # 当前最大阶元素与其阶
    for a in range(2, p):
        s = order_mod(a, p)
        if s > r:
            cur, r = a, s
        if r == p-1:
            return cur
    return None

def gauss_steps(p):
    """记录每一步阶的提升，复现构造过程"""
    steps = []
    found = set([1])
    cur, r = 1, 1
    for a in range(2, p):
        if a in found:
            continue
        s = order_mod(a, p)
        # 若 s 不整除 r，则 ord(ab) = lcm(r,s) > r
        import math
        lcm = r*s//math.gcd(r, s)
        if s > r:
            cur, r = a, s
        if lcm > r and r < p-1:
            # 用 cur*a 得到更大阶（这里简化：直接比较并提升）
            cand = cur*a % p
            oc = order_mod(cand, p)
            if oc > r:
                cur, r = cand, oc
        steps.append(r)
        # 把 ⟨cur⟩ 加入已排除集合
        x = 1
        for _ in range(r):
            found.add(x); x = x*cur % p
        if r == p-1:
            break
    return steps

primes = [7, 11, 13, 17, 19, 23, 79]
print("=" * 60)
for p in primes:
    g = primitive_root(p)
    gens = set(pow(g, k, p) for k in range(1, p))
    ok = len(gens) == p-1
    print("  p=%2d  原根 g=%2d  |⟨g⟩|=%d/%d  遍历 Z_p^*=%s" % (p, g, len(gens), p-1, ok))

# 复现 p=79 的高斯例子
p, g = 79, primitive_root(79)
print("=" * 60)
print("p=79 高斯例子：|2|=%d, 原根=%d（文中给出 6）" % (order_mod(2, 79), g))
orbit = [pow(g, k, p) for k in range(p-1)]
print("  ⟨%d⟩ 前 12 项: %s" % (g, orbit[:12]))

# 可视化：不同素数下逐步提升阶的过程
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for p in [17, 79]:
    st = gauss_steps(p)
    axes[0].plot(range(1, len(st)+1), st, 'o-', label='p=%d' % p)
axes[0].set_xlabel('迭代步'); axes[0].set_ylabel('当前最大阶')
axes[0].set_title('高斯构造：阶逐步提升到 p-1'); axes[0].legend()
axes[1].bar(range(1, 13), orbit[:12]); axes[1].axhline(79, color='r', ls='--', lw=0.8)
axes[1].set_title(r'$p=79$ 原根 $g=%d$ 的幂遍历' % g); axes[1].set_xlabel('k')
plt.tight_layout()
out = os.path.join(BASE_DIR, 'fig_00_06_prime_field_cyclic.png')
plt.savefig(out, dpi=130); plt.close()
print("图已保存:", out)
